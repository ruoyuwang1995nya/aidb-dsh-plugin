"""Standalone FastAPI HTTP service wrapping AIDB PostgreSQL operations.

Decouples shared PostgreSQL storage from per-user Sandbox/host workspaces:
clients upload VASP outputs over HTTP (individual files or .tar.gz bundles)
and query/detail/export records using Bearer token authentication.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hmac
import io
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from aidb_plugin import operations  # noqa: E402
from aidb_plugin.service import SessionAIDB  # noqa: E402

DEFAULT_MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MiB
DEFAULT_MAX_EXTRACT_FILES = 500
INLINE_EXPORT_MAX_BYTES = 8 * 1024 * 1024  # 8 MiB


@dataclass(frozen=True)
class TokenPrincipal:
    token: str
    role: str  # "read" or "write"
    owner: str


@dataclass(frozen=True)
class ServiceSettings:
    python_path: str
    aidb_root: str
    config_path: str
    state_dir: Path
    tokens: tuple[TokenPrincipal, ...] = field(default_factory=tuple)
    allow_unauthenticated: bool = False
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    query_timeout: float = 60.0
    batch_timeout: float = 600.0

    def runtime_dict(self) -> dict[str, Any]:
        return {
            "python": self.python_path,
            "aidb_root": self.aidb_root,
            "default_config_path": self.config_path,
            "query_timeout": self.query_timeout,
            "batch_timeout": self.batch_timeout,
        }


def _parse_tokens(raw: str) -> tuple[TokenPrincipal, ...]:
    principals: list[TokenPrincipal] = []
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        parts = item.split(":", 2)
        if len(parts) == 1:
            token, role, owner = parts[0], "write", "default"
        elif len(parts) == 2:
            token, role, owner = parts[0], parts[1].strip().lower(), "default"
        else:
            token, role, owner = parts[0], parts[1].strip().lower(), parts[2].strip() or "default"
        if role not in ("read", "write"):
            raise ValueError(f"Unsupported AIDB token role: {role!r}")
        if token:
            principals.append(TokenPrincipal(token=token, role=role, owner=owner))
    return tuple(principals)


def _discover_aidb_root() -> str:
    for env_key in ("AIDB_ROOT", "OAW_AIDB_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    bundled = REPO_ROOT / "runtime" / "aidb"
    if (bundled / "ai_ready_db" / "cli.py").is_file():
        return str(bundled)
    return str(bundled)


def load_settings_from_env() -> ServiceSettings:
    python_path = (
        os.environ.get("AIDB_PYTHON", "").strip()
        or os.environ.get("OAW_AIDB_PYTHON", "").strip()
        or sys.executable
    )
    aidb_root = _discover_aidb_root()
    config_path = (
        os.environ.get("AIDB_CONFIG_PATH", "").strip()
        or os.environ.get("OAW_AIDB_DEFAULT_CONFIG_PATH", "").strip()
        or os.environ.get("AI_READY_DB_CONFIG", "").strip()
    )
    state_dir = Path(
        os.environ.get("AIDB_SERVICE_STATE_DIR", "/var/lib/aidb-service").strip()
        or "/var/lib/aidb-service"
    )
    tokens = _parse_tokens(os.environ.get("AIDB_API_TOKENS", ""))
    allow_unauth = os.environ.get("AIDB_ALLOW_UNAUTHENTICATED", "0").strip() == "1"
    max_upload = int(os.environ.get("AIDB_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))
    query_timeout = float(os.environ.get("AIDB_QUERY_TIMEOUT", "60"))
    batch_timeout = float(os.environ.get("AIDB_ARCHIVE_TIMEOUT", "600"))
    return ServiceSettings(
        python_path=python_path,
        aidb_root=aidb_root,
        config_path=config_path,
        state_dir=state_dir,
        tokens=tokens,
        allow_unauthenticated=allow_unauth,
        max_upload_bytes=max_upload,
        query_timeout=query_timeout,
        batch_timeout=batch_timeout,
    )


def _safe_relative_path(raw_name: str) -> PurePosixPath:
    cleaned = raw_name.replace("\\", "/").strip().lstrip("/")
    if not cleaned:
        raise HTTPException(status_code=400, detail="Empty uploaded filename")
    rel = PurePosixPath(cleaned)
    if rel.is_absolute() or ".." in rel.parts or any(part in ("", ".") for part in rel.parts):
        raise HTTPException(status_code=400, detail=f"Invalid relative file path: {raw_name!r}")
    return rel


def _extract_tarball_safely(tar_bytes: bytes, dest_dir: Path, max_bytes: int) -> list[Path]:
    extracted: list[Path] = []
    total = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
            members = tf.getmembers()
            if len(members) > DEFAULT_MAX_EXTRACT_FILES:
                raise HTTPException(status_code=413, detail="Too many entries in uploaded archive")
            for member in members:
                if member.isdir():
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise HTTPException(status_code=400, detail=f"Unsupported archive entry: {member.name}")
                rel = _safe_relative_path(member.name)
                if member.size < 0 or total + member.size > max_bytes:
                    raise HTTPException(status_code=413, detail="Extracted archive exceeds size limit")
                target = (dest_dir / Path(*rel.parts)).resolve()
                if not target.is_relative_to(dest_dir.resolve()):
                    raise HTTPException(status_code=400, detail="Archive entry escapes upload root")
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, target.open("wb") as out:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise HTTPException(status_code=413, detail="Extracted archive exceeds size limit")
                        out.write(chunk)
                extracted.append(target)
    except tarfile.TarError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid tar archive: {exc}") from None
    return extracted


def _find_vasp_dirs(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        if "vasprun.xml" in filenames or "vasprun.xml.gz" in filenames:
            found.append(Path(dirpath))
    return sorted(found)


def _sanitize_result(value: Any, root: Path) -> Any:
    root_str = str(root.resolve())
    if isinstance(value, str):
        if value.startswith(root_str):
            rel = value[len(root_str):].lstrip("/")
            return rel or "."
        return value
    if isinstance(value, list):
        return [_sanitize_result(item, root) for item in value]
    if isinstance(value, dict):
        return {k: _sanitize_result(v, root) for k, v in value.items()}
    return value


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conditions: dict[str, Any] = Field(default_factory=lambda: {"limit": 20})
    deduplicate: bool = True
    session_id: str | None = Field(default=None, max_length=256)


class DetailRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    record_id: str | None = Field(default=None, min_length=1, max_length=512)
    result_id: str | None = Field(default=None, min_length=1, max_length=256)
    index: int | None = Field(default=None, ge=1)
    session_id: str | None = Field(default=None, max_length=256)


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    formats: list[str] = Field(default_factory=lambda: ["extxyz"], min_length=1)
    record_id: str | None = Field(default=None, min_length=1, max_length=512)
    result_id: str | None = Field(default=None, min_length=1, max_length=256)
    index: int | None = Field(default=None, ge=1)
    session_id: str | None = Field(default=None, max_length=256)


def create_app(settings: ServiceSettings | None = None) -> FastAPI:
    cfg = settings or load_settings_from_env()
    if not cfg.tokens and not cfg.allow_unauthenticated:
        raise RuntimeError(
            "AIDB_API_TOKENS must be configured (or set AIDB_ALLOW_UNAUTHENTICATED=1 for local dev)"
        )
    if cfg.aidb_root and cfg.aidb_root not in sys.path:
        sys.path.insert(0, cfg.aidb_root)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="AIDB Public PostgreSQL Service", version="0.1.0")

    def _authenticate(authorization: str | None = Header(default=None)) -> TokenPrincipal:
        if cfg.allow_unauthenticated and not cfg.tokens:
            return TokenPrincipal(token="", role="write", owner="anonymous")
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        supplied = authorization[len("Bearer "):].strip()
        for principal in cfg.tokens:
            if hmac.compare_digest(supplied, principal.token):
                return principal
        raise HTTPException(status_code=401, detail="Invalid Bearer token")

    def _require_read(principal: TokenPrincipal = Depends(_authenticate)) -> TokenPrincipal:
        return principal

    def _require_write(principal: TokenPrincipal = Depends(_authenticate)) -> TokenPrincipal:
        if principal.role != "write":
            raise HTTPException(status_code=403, detail="Write permission required")
        return principal

    def _session_id(principal: TokenPrincipal, requested: str | None) -> str:
        if requested and requested.strip():
            return f"svc:{principal.owner}:{requested.strip()}"
        return f"svc:{principal.owner}:default"

    def _status_snapshot(writable: bool = True) -> dict[str, Any]:
        try:
            res = operations.execute(
                "query",
                {"conditions": {"limit": 1}, "deduplicate": True},
                {"session_id": "svc:health", "workspace": str(cfg.state_dir)},
                cfg.runtime_dict(),
            )
            ok = res.get("status") == "complete"
            total = res.get("matched_count")
            if total is None:
                total = res.get("total")
            if total is None and isinstance(res.get("coverage"), dict):
                total = res["coverage"].get("records") or res["coverage"].get("total_records")
            binding = {
                "state": "bound" if ok else "error",
                "backend": "postgres",
                "writable": writable and ok,
                "default": True,
                "record_count": total,
            }
            readiness = {
                "read": {"ready": ok, "missing": [] if ok else [{"code": "database_unavailable", "field": "api_url", "message": res.get("message", "Database unavailable")}]},
                "archive": {"ready": ok and writable, "missing": [] if (ok and writable) else [{"code": "database_not_writable", "field": "api_url", "message": "Write permission or database unavailable"}]},
            }
            return {"ok": ok, "binding": binding, "readiness": readiness}
        except Exception as exc:
            return {
                "ok": False,
                "binding": {"state": "error", "backend": "postgres", "writable": False, "default": True, "record_count": None},
                "readiness": {
                    "read": {"ready": False, "missing": [{"code": "database_unavailable", "field": "api_url", "message": str(exc)}]},
                    "archive": {"ready": False, "missing": [{"code": "database_not_writable", "field": "api_url", "message": str(exc)}]},
                },
            }

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        snap = await asyncio.to_thread(_status_snapshot, True)
        if not snap["ok"]:
            raise HTTPException(status_code=503, detail=snap)
        return snap

    @app.get("/v1/status")
    async def v1_status(principal: TokenPrincipal = Depends(_require_read)) -> dict[str, Any]:
        snap = await asyncio.to_thread(_status_snapshot, principal.role == "write")
        return {"binding": snap["binding"], "readiness": snap["readiness"]}

    @app.post("/v1/query")
    async def v1_query(
        body: QueryRequest,
        principal: TokenPrincipal = Depends(_require_read),
    ) -> dict[str, Any]:
        sid = _session_id(principal, body.session_id)
        result = await asyncio.to_thread(
            operations.execute,
            "query",
            {"conditions": body.conditions, "deduplicate": body.deduplicate},
            {"session_id": sid, "workspace": str(cfg.state_dir)},
            cfg.runtime_dict(),
        )
        return _sanitize_result(result, cfg.state_dir)

    @app.post("/v1/detail")
    async def v1_detail(
        body: DetailRequest,
        principal: TokenPrincipal = Depends(_require_read),
    ) -> dict[str, Any]:
        sid = _session_id(principal, body.session_id)
        args = body.model_dump(exclude={"session_id"}, exclude_none=True)
        result = await asyncio.to_thread(
            operations.execute,
            "detail",
            args,
            {"session_id": sid, "workspace": str(cfg.state_dir)},
            cfg.runtime_dict(),
        )
        return _sanitize_result(result, cfg.state_dir)

    @app.post("/v1/export")
    async def v1_export(
        body: ExportRequest,
        principal: TokenPrincipal = Depends(_require_read),
    ) -> dict[str, Any]:
        sid = _session_id(principal, body.session_id)
        args = body.model_dump(exclude={"session_id"}, exclude_none=True)

        def _run_export() -> dict[str, Any]:
            result = operations.execute(
                "export",
                args,
                {"session_id": sid, "workspace": str(cfg.state_dir)},
                cfg.runtime_dict(),
            )
            if isinstance(result, dict) and result.get("export_id") and isinstance(result.get("files"), list):
                svc = SessionAIDB(cfg.state_dir, sid)
                export_dir = svc.root / "exports" / result["export_id"]
                enriched = []
                for item in result["files"]:
                    entry = dict(item)
                    file_path = export_dir / str(item.get("file_id", ""))
                    if file_path.is_file() and file_path.stat().st_size <= INLINE_EXPORT_MAX_BYTES:
                        entry["content"] = file_path.read_text(encoding="utf-8", errors="replace")
                    enriched.append(entry)
                result = {**result, "files": enriched}
            return _sanitize_result(result, cfg.state_dir)

        return await asyncio.to_thread(_run_export)

    @app.post("/v1/archive/upload")
    async def v1_archive_upload(
        files: list[UploadFile] = File(...),
        label: str | None = Form(default=None),
        session_id: str | None = Form(default=None),
        principal: TokenPrincipal = Depends(_require_write),
    ) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="At least one file is required")
        upload_root = (cfg.state_dir / "uploads" / uuid4().hex).resolve()
        upload_root.mkdir(parents=True, exist_ok=True)
        total_bytes = 0
        try:
            saved_paths: list[Path] = []
            for upload in files:
                raw_name = upload.filename or ""
                rel = _safe_relative_path(raw_name)
                chunks: list[bytes] = []
                while True:
                    chunk = await upload.read(65536)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > cfg.max_upload_bytes:
                        raise HTTPException(status_code=413, detail="Uploaded payload exceeds size limit")
                    chunks.append(chunk)
                content = b"".join(chunks)
                if len(files) == 1 and (raw_name.endswith(".tar.gz") or raw_name.endswith(".tgz")):
                    saved_paths.extend(_extract_tarball_safely(content, upload_root, cfg.max_upload_bytes))
                else:
                    target = (upload_root / Path(*rel.parts)).resolve()
                    if not target.is_relative_to(upload_root):
                        raise HTTPException(status_code=400, detail="Uploaded path escapes staging directory")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
                    saved_paths.append(target)

            vasp_dirs = _find_vasp_dirs(upload_root)
            if not vasp_dirs:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded files must contain vasprun.xml or vasprun.xml.gz",
                )

            sid = _session_id(principal, session_id)
            rel_upload_root = upload_root.relative_to(cfg.state_dir.resolve())

            def _run_archive() -> dict[str, Any]:
                if len(vasp_dirs) == 1:
                    rel_dir = vasp_dirs[0].relative_to(cfg.state_dir.resolve()).as_posix()
                    op = "archive"
                    op_args: dict[str, Any] = {"directory": rel_dir}
                else:
                    op = "archive_batch"
                    op_args = {"parent_directory": rel_upload_root.as_posix()}
                trusted = {
                    "session_id": sid,
                    "workspace": str(cfg.state_dir),
                }
                if op == "archive_batch":
                    trusted["archive_batch_id"] = uuid4().hex
                result = operations.execute(op, op_args, trusted, cfg.runtime_dict())
                sanitized = _sanitize_result(result, upload_root)
                sanitized = _sanitize_result(sanitized, cfg.state_dir)
                if isinstance(sanitized, dict):
                    sanitized["submitted_by"] = principal.owner
                    if label:
                        sanitized["source_label"] = label
                return sanitized

            return await asyncio.to_thread(_run_archive)
        finally:
            shutil.rmtree(upload_root, ignore_errors=True)

    return app


def get_app() -> FastAPI:
    return create_app()
