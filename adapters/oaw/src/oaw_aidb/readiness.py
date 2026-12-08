"""Inspect a card's default operating context and project it into public metadata."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

PROBE_TIMEOUT_SECONDS = 15
DEPENDENCY_CACHE_SECONDS = 30
REDACTED_PATH = "[redacted path]"
# Match quoted paths and paths embedded in diagnostics while preserving URLs and units.
_PATH_IN_TEXT = re.compile(
    r"""\b(?:https?|s3|postgresql(?:\+[a-z0-9_]+)?)://[^\s"']+|"""
    r"""["'](?:/|[A-Za-z]:[\\/]|\\\\)[^"'\r\n]+["']|"""
    r"""(?<![a-zA-Z0-9_./\\])(?:file:/+|/+(?![\s/])|[A-Za-z]:[\\/]|\\\\)[^\r\n"'<>|;()]+"""
)

_MISSING = {
    "python_missing": ("python", "Configure the scientific Python interpreter."),
    "python_unavailable": ("python", "The configured Python interpreter is unavailable."),
    "core_unavailable": ("aidb_root", "The AIDB core is unavailable."),
    "base_dependencies_unavailable": ("python", "The Python 3.12 scientific runtime failed its dependency check."),
    "runtime_probe_unavailable": ("python", "The scientific runtime status could not be verified."),
    "workspace_unavailable": ("workspace_root", "The card workspace cannot store session data."),
    "binding_lock_unavailable": ("workspace_root", "The card workspace cannot lock binding updates."),
    "binding_missing": ("binding", "Select a database or configure a default database."),
    "binding_stale": ("binding", "The current binding is stale or unreadable. An operator must repair it."),
    "binding_required": ("binding", "Run aidb_query to initialize the configured default binding."),
    "binding_read_only": ("binding", "Archiving requires a writable database binding."),
    "default_config_unavailable": ("default_config_path", "The configured default database is unavailable."),
    "database_unavailable": ("binding", "The bound database could not be read."),
    "database_probe_unavailable": ("binding", "Database access could not be verified."),
    "database_not_writable": ("binding", "The bound database storage is unavailable for writes."),
    "finetune_dependencies_unavailable": ("python", "The finetuning dependencies failed their import check."),
    "finetune_core_unavailable": ("aidb_root", "The finetuning configuration extractor is unavailable."),
    "checkpoint_missing": ("finetune_checkpoint", "Configure a finetuning checkpoint or supply a model for preparation."),
    "checkpoint_unavailable": ("finetune_checkpoint", "The configured finetuning checkpoint is unavailable."),
    "branch_missing": ("finetune_branch", "Configure a model branch or supply one for preparation."),
    "finetune_output_unavailable": ("finetune_output_root", "The finetuning output directory is unavailable."),
}


def _group(codes: list[str]) -> dict[str, Any]:
    return {
        "ready": not codes,
        "missing": [
            {"code": code, "field": _MISSING[code][0], "message": _MISSING[code][1]}
            for code in codes
        ],
    }


def _public_text(value: str, workspace: Path, finetune_output: Path | None = None) -> str:
    if value.startswith("/") and not value.startswith("//"):
        path = Path(value)
        for root, prefix in ((workspace, ""), (finetune_output, "finetune_output_root:")):
            if root is not None and path.is_relative_to(root):
                relative = path.relative_to(root)
                if ".." not in relative.parts:
                    return prefix + _PATH_IN_TEXT.sub(_redact_match, relative.as_posix())
    if value.startswith(("/", "file:/", "\\\\")) or re.match(r"^[A-Za-z]:[\\/]", value):
        return REDACTED_PATH
    return _PATH_IN_TEXT.sub(_redact_match, value)


def _redact_match(match: re.Match[str]) -> str:
    value = match[0]
    if value.startswith("postgresql"):
        try:
            url = urlsplit(value)
            host = url.hostname or ""
            port = f":{url.port}" if url.port else ""
            return urlunsplit((url.scheme, f"{host}{port}", url.path, "", ""))
        except ValueError:
            return REDACTED_PATH
    if not value.startswith(("http://", "https://", "s3://")):
        return REDACTED_PATH
    try:
        url = urlsplit(value)
    except ValueError:
        return REDACTED_PATH
    query = parse_qsl(url.query, keep_blank_values=True)
    sanitized = [(_public_text(key, Path()), _public_text(item, Path())) for key, item in query]
    fragment = _public_text(url.fragment, Path())
    if sanitized == query and fragment == url.fragment:
        return value
    return urlunsplit(url._replace(query=urlencode(sanitized), fragment=fragment))


def public_result(value: Any, workspace: Path, finetune_output: Path | None = None) -> Any:
    """Keep result fields and workspace-relative references, redacting host paths at the OAW seam."""
    if isinstance(value, str):
        return _public_text(value, workspace, finetune_output)
    if isinstance(value, list):
        return [public_result(item, workspace, finetune_output) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            label = _public_text(key, workspace, finetune_output)
            if label != key:
                suffix = 1
                prefix = label
                while label in value or label in result:
                    suffix += 1
                    label = f"{prefix} ({suffix})"
            result[label] = public_result(item, workspace, finetune_output)
        return result
    return value


def _writable_directory(path: Path) -> bool:
    try:
        while not path.exists() and not path.is_symlink() and path != path.parent:
            path = path.parent
        return path.is_dir() and os.access(path, os.W_OK | os.X_OK)
    except OSError:
        return False


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _read_binding(session_root: Path, workspace: Path, session_id: str) -> tuple[str, dict[str, Any]]:
    # The persisted SessionAIDB binding also remains inspectable without a scientific interpreter.
    try:
        value = json.loads((session_root / "binding.json").read_bytes())
    except (FileNotFoundError, NotADirectoryError):
        return "unbound", {}
    except (OSError, ValueError):
        return "stale", {}
    if not isinstance(value, dict):
        return "stale", {}
    try:
        if (
            value.get("session_id") == session_id
            and value.get("workspace") == str(workspace)
            and re.fullmatch(r"[a-f0-9]{32}", value.get("binding_id", ""))
            and Path(value["config_path"]).is_absolute()
            and hashlib.sha256(Path(value["config_path"]).read_bytes()).hexdigest() == value["config_sha256"]
        ):
            return "bound", value
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "stale", {}


def inspect(
    runtime: dict[str, Any], workspace: Path, session_id: str, operate_script: Path, *, verify_runtime: bool = True
) -> dict[str, Any]:
    """Report readiness for the card defaults without creating a session or database."""
    session_hash = hashlib.sha256(session_id.encode()).hexdigest()
    session_root = workspace / ".aidb-sessions" / session_hash
    state, binding = _read_binding(session_root, workspace, session_id)
    default = runtime.get("default_config_path")
    selected = binding.get("config_path") if state != "unbound" else default
    read_only = state == "unbound" or bool(binding.get("read_only"))
    if state == "unbound" and default:
        state = "default_available"
        selected = os.path.expanduser(default)
        if not Path(selected).is_absolute() or not _is_file(Path(selected)):
            state, selected = "default_unavailable", None

    python = runtime.get("python")
    interpreter = Path(os.path.expanduser(python)).absolute() if python else None
    python_ok = bool(interpreter and _is_file(interpreter) and os.access(interpreter, os.X_OK))
    core_root = workspace / Path(os.path.expanduser(runtime["aidb_root"]))
    core_ok = _is_file(operate_script) and _is_file(core_root / "ai_ready_db/cli.py")
    workspace_ok = _writable_directory(session_root)
    binding_lock_ok = workspace_ok and _writable_file(session_root / "binding.lock")
    base = []
    if not python_ok:
        base.append("python_unavailable" if python else "python_missing")
    if not core_ok:
        base.append("core_unavailable")
    if not workspace_ok:
        base.append("workspace_unavailable")

    health = {}
    database = {}
    if python_ok and core_ok and verify_runtime:
        health = _dependency_health(
            interpreter, operate_script, core_root, int(time.monotonic() // DEPENDENCY_CACHE_SECONDS)
        )
        if health.get("base"):
            base.append(health["base"])
        if selected:
            # Probe writability even for an unbound default so writable PostgreSQL defaults show archive-ready.
            probe_ro = read_only and state == "bound"
            database = _run_probe(interpreter, operate_script, core_root, "database",
                                  {"config_path": selected, "read_only": probe_ro}, timeout=3)
    elif python_ok and core_ok:
        base.append("runtime_probe_unavailable")
    if state == "default_available" and database.get("readable") is False:
        state = "default_unavailable"
    auto_writable_default = state == "default_available" and bool(database.get("writable"))
    if auto_writable_default:
        read_only = False
    writable = (state == "bound" and not read_only and database.get("writable")) or auto_writable_default
    binding_summary = {
        "status": state,
        "binding_id": binding.get("binding_id"),
        "default_configured": bool(default),
        "default_bound": state == "bound" and bool(
            default and os.path.realpath(os.path.expanduser(default)) == selected
        ),
        "read_only": state == "bound" and read_only,
        "writable": bool(writable),
        "record_count": database.get("record_count"),
    }
    unavailable = {
        "unbound": "binding_missing",
        "stale": "binding_stale",
        "default_unavailable": "default_config_unavailable",
    }.get(state)
    if database.get("unavailable"):
        base.append("database_probe_unavailable")
    read = base.copy()
    if unavailable:
        read.append(unavailable)
    elif state == "bound" and database.get("readable") is False:
        read.append("database_unavailable")
    elif state == "default_available" and workspace_ok and not binding_lock_ok:
        read.append("binding_lock_unavailable")

    archive = base.copy()
    if unavailable:
        archive.append(unavailable)
    elif read_only:
        archive.append("binding_read_only")
    elif database.get("writable") is False:
        archive.append("database_not_writable")
    if state == "bound" and workspace_ok and not binding_lock_ok:
        archive.append("binding_lock_unavailable")

    finetune = read.copy()
    if state == "default_available":
        finetune.append("binding_required")
    if state == "bound" and workspace_ok and not binding_lock_ok:
        finetune.append("binding_lock_unavailable")
    if health.get("finetune"):
        finetune.append(health["finetune"])
    if core_ok and not _is_file(core_root / "skills/dpa-fine-tuning/scripts/utils/config_extractor.py"):
        finetune.append("finetune_core_unavailable")
    checkpoint = runtime.get("finetune_checkpoint")
    if not checkpoint:
        finetune.append("checkpoint_missing")
    elif not _readable_checkpoint(workspace / Path(os.path.expanduser(checkpoint))):
        finetune.append("checkpoint_unavailable")
    if not runtime.get("finetune_branch"):
        finetune.append("branch_missing")
    output = runtime.get("finetune_output_root")
    output_dir = workspace / Path(os.path.expanduser(output)) if output else session_root / "finetune-data"
    if workspace_ok and not _writable_directory(output_dir):
        finetune.append("finetune_output_unavailable")

    return {
        "status": "ready" if not read else "needs_configuration",
        "session_id": _public_text(session_id, workspace),
        "python_executable": python_ok,
        "core_available": core_ok,
        "binding": binding_summary,
        "readiness": {"read": _group(read), "archive": _group(archive), "finetune": _group(finetune)},
    }


@lru_cache(maxsize=32)
def _dependency_health(interpreter, operate_script, core_root, _time_bucket):
    # Imports are expensive. Only dependency health is cached, so binding and record counts stay live.
    base = _run_probe(interpreter, operate_script, core_root, "base", {}, timeout=PROBE_TIMEOUT_SECONDS)
    if base.get("unavailable"):
        return {"base": "runtime_probe_unavailable"}
    if base.get("base"):
        return base
    finetune = _run_probe(interpreter, operate_script, core_root, "finetune", {}, timeout=PROBE_TIMEOUT_SECONDS)
    return {"finetune": "finetune_dependencies_unavailable"} if finetune.get("unavailable") else finetune


def _run_probe(interpreter, operate_script, core_root, check, arguments, *, timeout):
    try:
        process = subprocess.run(
            [str(interpreter), "-E", "-B", __file__, str(operate_script.parents[1]), str(core_root), check],
            input=json.dumps(arguments),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True,
            cwd=core_root, timeout=timeout,
        )
        result = json.loads(process.stdout)
        return result if isinstance(result, dict) else {"unavailable": True}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"unavailable": True}


def _probe_finetune_dependencies() -> dict:
    import importlib

    for module in ("dpdata", "torch", "deepmd.pt.utils.dataloader"):
        try:
            importlib.import_module(module)
        except Exception:
            return {"finetune": "finetune_dependencies_unavailable"}
    return {}


def _probe_database(config_path: str, read_only: bool) -> dict:
    from aidb_ops import open_workspace, workspace_config

    result = {"readable": False, "writable": False}
    try:
        config, _ = workspace_config(config_path, reading=read_only)
        return open_workspace(config).probe(read_only=read_only)
    except Exception:
        # Config parsers and PostgreSQL probes can fail; only structured status leaves the probe.
        pass
    return result


def _writable_file(path: Path) -> bool:
    try:
        if path.exists() or path.is_symlink():
            return path.is_file() and os.access(path, os.W_OK)
        return _writable_directory(path.parent)
    except OSError:
        return False


def _readable_checkpoint(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0 and os.access(path, os.R_OK)
    except OSError:
        return False


if __name__ == "__main__":
    from contextlib import redirect_stdout

    core, source, check = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    sys.path[:0] = [str(core / "python"), str(core / "skills/ai-ready-db/scripts")]
    from aidb_plugin.environment import diagnose
    from aidb_plugin.operations import runtime_environment

    runtime = {"aidb_root": str(source), "python": sys.executable}
    _, _, env = runtime_environment(runtime)
    sys.path[2:2] = env["PYTHONPATH"].split(os.pathsep)
    with redirect_stdout(sys.stderr):
        if check == "base":
            outcome = {"base": "base_dependencies_unavailable"} if diagnose("query", {}, runtime) else {}
        elif check == "finetune":
            outcome = _probe_finetune_dependencies()
        else:
            outcome = _probe_database(**json.load(sys.stdin))
    print(json.dumps(outcome))
