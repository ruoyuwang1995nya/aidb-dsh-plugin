"""OAW subprocess bridge to the untouched AIDB core (scripts/operate.py)."""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryFile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from open_agent_world.plugin_api import NodeResourceContext
from .readiness import inspect, public_result

PACKAGE_DIR = Path(__file__).resolve().parent


def _discover_core_root() -> Path:
    """Support both packaged layout (oaw_aidb/core/) and monorepo layout (repo root)."""
    bundled = PACKAGE_DIR / "core"
    if (bundled / "scripts" / "operate.py").is_file():
        return bundled
    for candidate in PACKAGE_DIR.parents:
        if (candidate / "scripts" / "operate.py").is_file() and (
            candidate / "python" / "aidb_plugin" / "operations.py"
        ).is_file():
            return candidate
    return bundled


CORE_ROOT = _discover_core_root()
OPERATE_SCRIPT = CORE_ROOT / "scripts" / "operate.py"
BUNDLED_AIDB_ROOT = CORE_ROOT / "runtime" / "aidb"
RUNTIME_CONFIG_FILE = "runtime.json"

MAX_STDIN_BYTES = 1024 * 1024
MAX_STDOUT_BYTES = 16 * 1024 * 1024
MAX_STDERR_BYTES = 16 * 1024 * 1024
STDERR_TAIL_BYTES = 65536
CANCEL_GRACE_SECONDS = 3.0
POLL_INTERVAL_SECONDS = 0.05

WRITE_OPERATIONS = frozenset({
    "archive",
    "archive_batch",
    "archive_batch_retry",
    "record_vasp_task",
    "export",
    "prepare_finetune",
    "confirm_finetune",
})

LONG_OPERATIONS = frozenset({
    "archive",
    "archive_batch",
    "archive_batch_retry",
    "record_vasp_task",
    "export",
    "prepare_finetune",
    "confirm_finetune",
})


def read_runtime_config(storage_path: Path) -> dict[str, Any]:
    path = storage_path / RUNTIME_CONFIG_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_runtime_config(storage_path: Path, config: dict[str, Any]) -> None:
    storage_path.mkdir(parents=True, exist_ok=True)
    target = storage_path / RUNTIME_CONFIG_FILE
    tmp = target.with_name(f"{target.name}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)


def _nonempty(value: Any) -> str | None:
    if isinstance(value, str):
        trimmed = value.strip()
        return trimmed or None
    return None


def _configured_timeout(value: Any, default: float) -> float:
    try:
        seconds = float(value)
    except (ValueError, TypeError):
        return default
    return seconds if math.isfinite(seconds) and seconds > 0 else default


def resolve_runtime(storage_path: Path) -> tuple[dict[str, Any], str]:
    """Merge card runtime.json with environment fallbacks; return (runtime, workspace)."""
    saved = read_runtime_config(storage_path)
    python_path = _nonempty(saved.get("python")) or _nonempty(os.environ.get("OAW_AIDB_PYTHON"))
    aidb_root = (
        _nonempty(saved.get("aidb_root"))
        or _nonempty(os.environ.get("OAW_AIDB_ROOT"))
        or str(BUNDLED_AIDB_ROOT)
    )
    default_config_path = (
        _nonempty(saved.get("default_config_path"))
        or _nonempty(os.environ.get("OAW_AIDB_DEFAULT_CONFIG_PATH"))
        or _nonempty(os.environ.get("AI_READY_DB_CONFIG"))
    )
    workspace_root = (
        _nonempty(saved.get("workspace_root"))
        or _nonempty(os.environ.get("OAW_AIDB_WORKSPACE_ROOT"))
        or str(storage_path)
    )
    finetune_checkpoint = (
        _nonempty(saved.get("finetune_checkpoint"))
        or _nonempty(os.environ.get("OAW_AIDB_FINETUNE_CHECKPOINT"))
    )
    finetune_branch = (
        _nonempty(saved.get("finetune_branch"))
        or _nonempty(os.environ.get("OAW_AIDB_FINETUNE_BRANCH"))
    )
    finetune_output_root = (
        _nonempty(saved.get("finetune_output_root"))
        or _nonempty(os.environ.get("OAW_AIDB_FINETUNE_OUTPUT_ROOT"))
    )
    query_timeout = _configured_timeout(saved.get("query_timeout"), 60.0)
    batch_timeout = _configured_timeout(saved.get("batch_timeout"), 600.0)

    runtime: dict[str, Any] = {
        "aidb_root": aidb_root,
        "query_timeout": query_timeout,
        "batch_timeout": batch_timeout,
    }
    if python_path:
        runtime["python"] = python_path
    if default_config_path:
        runtime["default_config_path"] = default_config_path
    if finetune_checkpoint:
        runtime["finetune_checkpoint"] = finetune_checkpoint
    if finetune_branch:
        runtime["finetune_branch"] = finetune_branch
    if finetune_output_root:
        runtime["finetune_output_root"] = finetune_output_root

    return runtime, os.path.realpath(os.path.expanduser(workspace_root))


def resolve_api_config(storage_path: Path) -> tuple[str | None, str | None, float, float]:
    """Return (api_url, api_token, query_timeout, batch_timeout) when remote HTTP service mode is configured."""
    saved = read_runtime_config(storage_path)
    api_url = _nonempty(saved.get("api_url")) or _nonempty(os.environ.get("OAW_AIDB_API_URL"))
    api_token = _nonempty(saved.get("api_token")) or _nonempty(os.environ.get("OAW_AIDB_API_TOKEN"))
    query_timeout = _configured_timeout(saved.get("query_timeout"), 60.0)
    batch_timeout = _configured_timeout(saved.get("batch_timeout"), 600.0)
    return (api_url.rstrip("/") if api_url else None, api_token, query_timeout, batch_timeout)


def _http_json(
    method: str,
    url: str,
    token: str | None,
    body: dict[str, Any] | None = None,
    *,
    timeout: float = 60.0,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read(MAX_STDOUT_BYTES + 1)
    except HTTPError as exc:
        detail = exc.read(8192).decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict) and "detail" in parsed:
                detail = str(parsed["detail"])
        except ValueError:
            pass
        return {"status": "failed", "http_status": exc.code, "message": detail or f"HTTP {exc.code}"}
    except (URLError, TimeoutError, OSError) as exc:
        return {"status": "unavailable", "message": f"AIDB API unreachable: {exc}"}
    if len(raw) > MAX_STDOUT_BYTES:
        return {"status": "failed", "message": "AIDB API response exceeds 16 MiB"}
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        return parsed if isinstance(parsed, dict) else {"status": "complete", "result": parsed}
    except ValueError:
        return {"status": "failed", "message": "Invalid JSON returned by AIDB API"}


def _http_multipart_upload(
    url: str,
    token: str | None,
    files: list[tuple[str, bytes]],
    form_fields: dict[str, str],
    *,
    timeout: float = 600.0,
) -> dict[str, Any]:
    boundary = f"----oaw-aidb-{uuid4().hex}"
    parts: list[bytes] = []
    for name, value in form_fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )
    for filename, content in files:
        safe_name = filename.replace('"', "_").replace("\r", "").replace("\n", "")
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="{safe_name}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
        )
        parts.append(content)
        parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(parts)

    headers = {
        "Accept": "application/json",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = Request(url, data=payload, headers=headers, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read(MAX_STDOUT_BYTES + 1)
    except HTTPError as exc:
        detail = exc.read(8192).decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict) and "detail" in parsed:
                detail = str(parsed["detail"])
        except ValueError:
            pass
        return {"status": "failed", "http_status": exc.code, "message": detail or f"HTTP {exc.code}"}
    except (URLError, TimeoutError, OSError) as exc:
        return {"status": "write_unverified", "message": f"AIDB archive upload interrupted: {exc}"}
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        return parsed if isinstance(parsed, dict) else {"status": "complete", "result": parsed}
    except ValueError:
        return {"status": "write_unverified", "message": "Invalid JSON returned by AIDB API"}


def _remote_status(api_url: str, api_token: str | None, timeout: float) -> dict[str, Any]:
    res = _http_json("GET", f"{api_url}/v1/status", api_token, timeout=min(timeout, 15.0))
    if isinstance(res.get("binding"), dict) and isinstance(res.get("readiness"), dict):
        return {"binding": res["binding"], "readiness": res["readiness"]}
    msg = str(res.get("message") or "Remote AIDB service unavailable")
    return {
        "binding": {"state": "error", "backend": "postgres", "writable": False, "default": True, "record_count": None},
        "readiness": {
            "read": {"ready": False, "missing": [{"code": "database_unavailable", "field": "api_url", "message": msg}]},
            "archive": {"ready": False, "missing": [{"code": "database_not_writable", "field": "api_url", "message": msg}]},
        },
    }


def _collect_local_vasp_files(workspace_path: Path, arguments: dict[str, Any]) -> list[tuple[str, bytes]]:
    targets: list[Path] = []
    if arguments.get("directory"):
        targets.append((workspace_path / str(arguments["directory"])).resolve())
    elif arguments.get("directories"):
        for d in arguments["directories"]:
            targets.append((workspace_path / str(d)).resolve())
    elif arguments.get("parent_directory"):
        parent = (workspace_path / str(arguments["parent_directory"])).resolve()
        if parent.is_dir() and parent.is_relative_to(workspace_path.resolve()):
            for dirpath, _dirnames, filenames in os.walk(parent):
                if "vasprun.xml" in filenames or "vasprun.xml.gz" in filenames:
                    targets.append(Path(dirpath))

    vasp_names = (
        "vasprun.xml", "vasprun.xml.gz",
        "OUTCAR", "OUTCAR.gz",
        "INCAR", "INCAR.gz",
        "POSCAR", "POSCAR.gz",
        "KPOINTS", "KPOINTS.gz",
    )
    collected: list[tuple[str, bytes]] = []
    ws_resolved = workspace_path.resolve()
    for target in targets:
        if not target.is_dir() or not target.is_relative_to(ws_resolved):
            continue
        rel_dir = target.relative_to(ws_resolved).as_posix()
        prefix = "" if rel_dir in ("", ".") else f"{rel_dir}/"
        for name in vasp_names:
            candidate = target / name
            if candidate.is_file() and candidate.resolve().is_relative_to(ws_resolved):
                collected.append((f"{prefix}{name}", candidate.read_bytes()))
    return collected


def session_id_for(node_id: str) -> str:
    return f"oaw:{node_id}"


def inspect_status(resource: NodeResourceContext, _arguments: dict[str, Any]) -> dict[str, Any]:
    """Inspect the same sanitized metadata shown by tools."""
    api_url, api_token, query_timeout, _ = resolve_api_config(resource.storage_path)
    if api_url:
        return _remote_status(api_url, api_token, query_timeout)
    runtime, workspace = resolve_runtime(resource.storage_path)
    return inspect(runtime, Path(workspace), session_id_for(resource.node_id), OPERATE_SCRIPT,
                   verify_runtime=not resource.cancelled.is_set())


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + CANCEL_GRACE_SECONDS
    while time.monotonic() < deadline:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(POLL_INTERVAL_SECONDS)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def execute_operation(
    resource: NodeResourceContext,
    operation: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Run an existing operation and return its public result with current card metadata."""
    session_id = session_id_for(resource.node_id)
    api_url, api_token, query_timeout, batch_timeout = resolve_api_config(resource.storage_path)
    if api_url:
        args = dict(arguments)
        uploaded_b64 = args.pop("_uploaded_files", None)
        if operation in ("archive", "archive_batch"):
            upload_pairs: list[tuple[str, bytes]] = []
            if isinstance(uploaded_b64, list):
                for item in uploaded_b64:
                    if isinstance(item, dict) and isinstance(item.get("filename"), str) and isinstance(item.get("content_b64"), str):
                        upload_pairs.append((item["filename"], base64.b64decode(item["content_b64"])))
            if not upload_pairs:
                _, workspace = resolve_runtime(resource.storage_path)
                upload_pairs = _collect_local_vasp_files(Path(workspace), args)
            if not upload_pairs:
                result: dict[str, Any] = {
                    "status": "not_found",
                    "message": "No vasprun.xml or vasprun.xml.gz found to upload for archiving.",
                }
            else:
                form = {"session_id": session_id}
                label = args.get("directory") or args.get("parent_directory")
                if isinstance(label, str) and label.strip():
                    form["label"] = label.strip()
                result = _http_multipart_upload(
                    f"{api_url}/v1/archive/upload",
                    api_token,
                    upload_pairs,
                    form,
                    timeout=batch_timeout,
                )
        elif operation == "query":
            result = _http_json(
                "POST",
                f"{api_url}/v1/query",
                api_token,
                {**args, "session_id": session_id},
                timeout=query_timeout,
            )
        elif operation == "detail":
            result = _http_json(
                "POST",
                f"{api_url}/v1/detail",
                api_token,
                {**args, "session_id": session_id},
                timeout=query_timeout,
            )
        elif operation == "export":
            result = _http_json(
                "POST",
                f"{api_url}/v1/export",
                api_token,
                {**args, "session_id": session_id},
                timeout=batch_timeout,
            )
        else:
            result = {"status": "unsupported", "message": f"Unsupported remote operation: {operation}"}
        summary = _remote_status(api_url, api_token, query_timeout)
        return {**result, "binding": summary["binding"], "readiness": summary["readiness"]}

    runtime, workspace = resolve_runtime(resource.storage_path)
    workspace_path = Path(workspace)
    if operation == "bind" and not arguments:
        return inspect(runtime, workspace_path, session_id, OPERATE_SCRIPT,
                       verify_runtime=not resource.cancelled.is_set())
    try:
        result = _run_operation(resource, operation, arguments, runtime, workspace_path, session_id)
    except OSError:
        result = {"status": "needs_configuration", "message": "无法访问 AIDB 运行环境或工作区。"}
    interrupted = resource.cancelled.is_set() or result.get("status") in ("cancelled", "timeout", "write_unverified")
    summary = inspect(runtime, workspace_path, session_id, OPERATE_SCRIPT, verify_runtime=not interrupted)
    finetune_output = None
    output = runtime.get("finetune_output_root")
    if output and operation in ("prepare_finetune", "confirm_finetune"):
        finetune_output = Path(os.path.realpath(workspace_path / os.path.expanduser(output)))
    public = public_result(result, workspace_path, finetune_output)
    return {**public, "binding": summary["binding"], "readiness": summary["readiness"]}


def _run_operation(
    resource: NodeResourceContext,
    operation: str,
    arguments: dict[str, Any],
    runtime: dict[str, Any],
    workspace_path: Path,
    session_id: str,
) -> dict[str, Any]:
    python_path = runtime.get("python")
    if not python_path:
        return {
            "status": "needs_configuration",
            "capability": "base",
            "message": "请配置 AIDB 科学环境 Python 3.12 解释器路径（卡片配置 python 或环境变量 OAW_AIDB_PYTHON）。",
            "repair": "在卡片设置中填写 Python 3.12 科学环境路径，或由平台在 worker-common.env 配置 OAW_AIDB_PYTHON。",
        }

    resolved_python = Path(os.path.expanduser(python_path)).absolute()
    if not resolved_python.is_file() or not os.access(resolved_python, os.X_OK):
        return {
            "status": "needs_configuration",
            "capability": "base",
            "message": "配置的 Python 解释器不可执行。",
            "repair": "确认 Python 3.12 科学虚拟环境已创建且路径有效。",
        }

    if not OPERATE_SCRIPT.is_file():
        return {
            "status": "needs_configuration",
            "capability": "base",
            "message": "缺少 AIDB 核心入口脚本。",
        }

    workspace_path.mkdir(parents=True, exist_ok=True)

    trusted_context: dict[str, Any] = {
        "session_id": session_id,
        "workspace": str(workspace_path),
    }
    if operation in ("archive_batch", "archive_batch_retry"):
        trusted_context["archive_batch_id"] = uuid4().hex

    payload = {
        "operation": operation,
        "args": arguments,
        "trusted_context": trusted_context,
        "runtime": runtime,
    }
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_STDIN_BYTES:
        return {"status": "needs_clarification", "message": "Operation request exceeds 1 MiB"}

    timeout = float(
        runtime["batch_timeout"] if operation in LONG_OPERATIONS else runtime["query_timeout"]
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("AI_READY_DB_") and key not in ("PYTHONPATH", "PYTHONHOME")
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(workspace_path / Path(os.path.expanduser(runtime["aidb_root"])))

    unverified = "write_unverified" if operation in WRITE_OPERATIONS else "failed"
    with TemporaryFile() as stdin, TemporaryFile() as stdout, TemporaryFile() as stderr:
        stdin.write(encoded)
        stdin.seek(0)
        with subprocess.Popen(
            [str(resolved_python), "-B", str(OPERATE_SCRIPT)], stdin=stdin, stdout=stdout, stderr=stderr,
            cwd=workspace_path, env=env, start_new_session=True,
        ) as proc:
            deadline = time.monotonic() + timeout
            while True:
                exited = proc.poll() is not None
                stderr_size = os.fstat(stderr.fileno()).st_size
                if os.fstat(stdout.fileno()).st_size > MAX_STDOUT_BYTES or stderr_size > MAX_STDERR_BYTES:
                    _terminate_process_group(proc)
                    return {"status": unverified, "message": "AIDB 响应体积超出上限（16 MiB）。"}
                if exited:
                    break
                cancelled = resource.cancelled.is_set()
                if cancelled or time.monotonic() >= deadline:
                    _terminate_process_group(proc)
                    state = "cancelled" if cancelled else "timeout"
                    message = "AIDB 操作已取消。" if cancelled else f"AIDB 操作超时（{timeout:g}s）。"
                    if operation in WRITE_OPERATIONS:
                        state = "write_unverified"
                        message += "写入状态未核实，请查询或使用批次回执确认。"
                    return {"status": state, "message": message}
                resource.cancelled.wait(POLL_INTERVAL_SECONDS)
        stdout.seek(0)
        stdout_bytes = stdout.read(MAX_STDOUT_BYTES + 1)
        stderr.seek(max(0, stderr_size - STDERR_TAIL_BYTES))
        stderr_bytes = stderr.read(STDERR_TAIL_BYTES)
    if len(stdout_bytes) > MAX_STDOUT_BYTES:
        return {"status": unverified, "message": "AIDB 响应体积超出上限（16 MiB）。"}

    stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if not stdout_text:
        return {
            "status": unverified,
            "message": stderr_text[-2000:] or f"AIDB 子进程异常退出（code={proc.returncode}）。",
        }
    try:
        result = json.loads(stdout_text)
    except ValueError:
        return {
            "status": unverified,
            "message": f"AIDB 返回了非 JSON 输出：{stdout_text[-1000:]}",
        }
    if not isinstance(result, dict):
        return {"status": unverified, "message": "AIDB 返回了非对象响应。"}
    return result
