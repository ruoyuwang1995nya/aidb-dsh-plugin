"""Host-owned structured operation entry; model arguments never provide identity."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

from .service import AIDBError, InstalledSkillQuery, SessionAIDB, frame_identity
from .facts import record_summary

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SKILL_SCRIPT = PACKAGE_ROOT / "skills" / "ai-ready-db" / "scripts" / "aidb_ops.py"


def managed_import_paths(aidb_root):
    """Return the source and scientific import paths for the installed bundle."""
    bundled_source = PACKAGE_ROOT / "runtime" / "aidb"
    dependencies = PACKAGE_ROOT / "runtime" / "site-packages"
    if isinstance(aidb_root, str) and aidb_root and Path(aidb_root).expanduser().resolve() == bundled_source:
        return [str(bundled_source), str(dependencies)]
    return []


def runtime_environment(runtime):
    """Validate explicitly selected source/interpreter and isolate import discovery."""
    for key in ("aidb_root", "python"):
        if not isinstance(runtime.get(key), str) or not runtime[key]:
            raise AIDBError("请明确配置 " + key, "needs_configuration")
    root = Path(runtime["aidb_root"]).expanduser().resolve()
    python_command = Path(runtime["python"]).expanduser()
    located = shutil.which(str(python_command)) if python_command.parent == Path(".") else str(python_command)
    if located is None:
        raise AIDBError("找不到 AIDB 所需的 Python 解释器：" + str(python_command), "needs_configuration")
    python = Path(located).absolute()
    if not (root / "ai_ready_db" / "cli.py").is_file():
        raise AIDBError("aidb_root 必须指向 AIDB 本体源码", "needs_configuration")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise AIDBError("python 不是可执行的已有科学解释器", "needs_configuration")
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("AI_READY_DB_") or key in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(key)
    sources = managed_import_paths(str(root)) or [str(root)]
    env.update(PYTHONPATH=os.pathsep.join(sources), PYTHONDONTWRITEBYTECODE="1", _AIDB_OPS_RUNTIME="1")
    return root, python, env


def preflight(runtime, config_path, *, reading=False):
    """Validate the scientific runtime and config, requiring existing storage for a read-only selection."""
    root, python, env = runtime_environment(runtime)
    probe = """import json,sys,importlib.util
from pathlib import Path
import ase, yaml, numpy, h5py, sqlalchemy, psycopg
from pymatgen.io.vasp.outputs import Vasprun, Outcar
from ai_ready_db.database.factory import create_database, repository_bundle
from ai_ready_db.core.normalization import normalize_json_record
import ai_ready_db
spec=importlib.util.spec_from_file_location('aidb_ops',sys.argv[1]); ops=importlib.util.module_from_spec(spec); spec.loader.exec_module(ops)
config,path=ops.workspace_config(sys.argv[2],reading=sys.argv[3]=='read')
print(json.dumps({'aidb_module':str(Path(ai_ready_db.__file__).resolve()),'config_path':str(path)}))
"""
    proc = subprocess.run([str(python), "-B", "-c", probe, str(SKILL_SCRIPT), str(config_path),
                           "read" if reading else "bind"],
                          cwd=root, env=env, text=True, capture_output=True, timeout=30)
    if proc.returncode:
        raise AIDBError("科学环境或数据库配置预检失败：" + proc.stderr.strip()[-3000:], "needs_configuration")
    facts = json.loads(proc.stdout)
    if not Path(facts["aidb_module"]).is_relative_to(root):
        raise AIDBError("解释器未加载所配置的 AIDB 本体", "needs_configuration")
    return {"aidb_root": str(root), "python": str(python), "skill_script": str(SKILL_SCRIPT), **facts}


def session(context, runtime):
    """Build a session exclusively from trusted host context and explicit runtime."""
    if not isinstance(context, dict) or not context.get("session_id") or not context.get("workspace"):
        raise AIDBError("宿主必须提供可信会话身份与工作区", "needs_configuration")
    root, python, env = runtime_environment(runtime)
    workspace = Path(context["workspace"]).expanduser().resolve(strict=True)
    if not workspace.is_dir():
        raise AIDBError("宿主工作区不是目录", "needs_configuration")
    return SessionAIDB(workspace, context["session_id"], query_database=InstalledSkillQuery(
        SKILL_SCRIPT, str(python), timeout=runtime.get("query_timeout", 60), env=env))


def _default_is_postgres(runtime):
    default = runtime.get("default_config_path")
    if not isinstance(default, str) or not default.strip():
        return False
    try:
        import yaml
        data = yaml.safe_load(Path(default).expanduser().read_text(encoding="utf-8"))
        pg = data.get("postgres") if isinstance(data, dict) else None
        return isinstance(pg, dict) and pg.get("enabled", True) is not False
    except Exception:
        return False


def _ensure_writable_binding(service, runtime):
    """Auto-bind a configured PostgreSQL default as writable so users can archive without manual bind."""
    if service.binding(allow_missing=True) is None and _default_is_postgres(runtime):
        evidence = preflight(runtime, Path(runtime["default_config_path"]).expanduser(), reading=False)
        service.bind(evidence["config_path"], default=False)


def preflight_default(runtime):
    """Resolve the host's default independently of the session working directory."""
    path = Path(runtime["default_config_path"]).expanduser()
    if not path.is_absolute():
        raise AIDBError("默认 AIDB 配置需要绝对路径，请检查 default_config_path 或 AI_READY_DB_CONFIG", "needs_configuration")
    return preflight(runtime, path, reading=True)["config_path"]


def execute(operation, args, trusted_context, runtime):
    """Execute public operations; callers must never derive trusted_context from model JSON."""
    try:
        from .environment import diagnose
        # Runtime selection is checked before importing scientific packages.
        runtime_environment(runtime)
        diagnostic = diagnose(operation, args, runtime)
        if diagnostic:
            return diagnostic
        service = session(trusted_context, runtime)
        if operation in ("prepare_finetune", "confirm_finetune"):
            from .finetune import prepare_finetune, confirm_finetune
            return prepare_finetune(service, args, runtime) if operation == "prepare_finetune" else confirm_finetune(service, args)
        if operation == "record_vasp_task":
            from .task_archive import record_vasp_task
            _ensure_writable_binding(service, runtime)
            return record_vasp_task(service, args.get("task_snapshot"))
        if operation == "bind":
            evidence = preflight(runtime, args.get("config_path", ""))
            return {**service.bind(evidence["config_path"]), "runtime": evidence}
        if operation == "query":
            _ensure_writable_binding(service, runtime)
            select_default = (lambda: preflight_default(runtime)) if runtime.get("default_config_path") is not None else None
            value = service.query(args.get("conditions"), deduplicate=args.get("deduplicate", True),
                                  select_default=select_default)
            value["parent_session_id"] = trusted_context.get("parent_session_id")
            published = service.publish(value)
            published["outcome"] = "matched" if value["records"] else "zero_hits"
            published["excluded_count"] = len(value["excluded"])
            published["records"] = published["records"][:20]
            while len(json.dumps(published, ensure_ascii=False).encode()) > 32768 and published["records"]:
                published["records"].pop()
            published["preview_count"] = len(published["records"])
            published["preview_truncated"] = len(value["records"]) > len(published["records"])
            return published
        if operation in ("archive_batch", "archive_batch_retry"):
            from .batch_archive import run_batch
            if operation == "archive_batch":
                _ensure_writable_binding(service, runtime)
            return run_batch(service, args, parent_session_id=trusted_context.get("parent_session_id"),
                             retry=operation == "archive_batch_retry",
                             batch_id=trusted_context.get("archive_batch_id"))
        if operation == "archive_batch_receipt":
            from .batch_archive import batch_page, batch_candidates
            if args.get("batch_id") is None:
                return batch_candidates(service, offset=args.get("offset", 0), limit=args.get("limit", 20))
            return batch_page(service, args.get("batch_id"), offset=args.get("offset", 0), limit=args.get("limit", 20),
                              item_index=args.get("item_index"), attempt_offset=args.get("attempt_offset", 0))
        if operation == "archive":
            from .archive import archive_vasp_result
            _ensure_writable_binding(service, runtime)
            value = archive_vasp_result(service, args.get("directory"), parent_session_id=trusted_context.get("parent_session_id"))
            return value
        if operation == "archive_receipt":
            from .archive import read_archive_receipt
            return read_archive_receipt(service, args.get("receipt_id"))
        if operation == "detail":
            _ensure_writable_binding(service, runtime)
            record_id = selected_record(service, args)
            expected = args.get("binding_id")
            if args.get("result_id") is not None:
                selected_binding = service.result(args["result_id"])["binding_id"]
                if expected is not None and expected != selected_binding:
                    raise AIDBError("此选择的数据库绑定不一致", "stale_binding")
                expected = selected_binding
            value = service.detail(record_id, binding_id=expected)
            value["parent_session_id"] = trusted_context.get("parent_session_id")
            return service.publish(value)
        if operation in ("export", "export_receipt", "export_file"):
            from aidb_plugin import export_delivery
            _ensure_writable_binding(service, runtime)
            if operation == "export":
                return export_delivery.generate(service, args, selected_record(service, args), trusted_context.get("parent_session_id"))
            return (export_delivery.read_receipt if operation == "export_receipt" else export_delivery.read_file)(service, args)
        if operation == "content":
            result = service.result(args.get("result_id", ""))
            matches = [r for r in result["records"] if r.get("record_id") == args.get("record_id")]
            if len(matches) != 1:
                raise AIDBError("记录不属于此持久结果", "not_found")
            offset, limit = args.get("offset", 0), args.get("limit", 65536)
            if type(offset) is not int or type(limit) is not int or offset < 0 or not 1 <= limit <= 65536:
                raise AIDBError("完整字段分页要求 offset >= 0、1 <= limit <= 65536", "needs_clarification")
            content = json.dumps(matches[0], ensure_ascii=False, allow_nan=False)
            return {"status": "complete", "kind": "aidb_record_content", "session_id": service.session_id,
                    "binding_id": result["binding_id"], "result_id": args["result_id"],
                    "record_id": args["record_id"], "historical_snapshot": True,
                    "offset": offset, "text": content[offset:offset + limit], "total": len(content),
                    "next_offset": offset + limit if offset + limit < len(content) else None}
        if operation == "result":
            result = service.result(args.get("result_id", ""))
            offset, limit = args.get("offset", 0), args.get("limit", 20)
            if type(offset) is not int or type(limit) is not int or offset < 0 or not 1 <= limit <= 50:
                raise AIDBError("结果分页要求 offset >= 0、1 <= limit <= 50", "needs_clarification")
            records = result["records"][offset:offset + limit]
            if args.get("summary") is True:
                records = [record_summary(r, frame_verified=frame_identity(r) is not None) for r in records]
            while len(json.dumps(records, ensure_ascii=False).encode()) > 2 * 1024 * 1024:
                if len(records) == 1:
                    raise AIDBError("该记录超过列表传输上限，请使用记录详情入口", "unavailable")
                records.pop()
            return {"status": "complete", "kind": "aidb_result_page", "historical_snapshot": True, "result_id": args["result_id"],
                    "binding_id": result["binding_id"], "session_id": service.session_id,
                    "parent_session_id": result.get("parent_session_id"),
                    "records": records, "total": len(result["records"]), "offset": offset,
                    "next_offset": offset + len(records) if offset + len(records) < len(result["records"]) else None,
                    "conditions": result.get("conditions"), "host_filter": result.get("host_filter"),
                    "duplicates": result.get("duplicates"), "coverage": result.get("coverage"),
                    "excluded_count": len(result.get("excluded", [])),
                    "excluded": result.get("excluded", [])[:50]}
        raise AIDBError("尚不支持此操作：" + str(operation), "unsupported")
    except AIDBError as exc:
        return {"status": exc.status, "message": str(exc)}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "message": "科学环境预检超时"}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "needs_configuration", "message": str(exc)}


def selected_record(service, args):
    """Resolve an explicit ID or a 1-based position in this owned, current-binding result."""
    record_id, index = args.get("record_id"), args.get("index")
    if record_id is not None and (not isinstance(record_id, str) or not record_id.strip()):
        raise AIDBError("请提供明确记录 ID", "needs_clarification")
    if args.get("result_id") is not None:
        result = service.result(args["result_id"])
        ids = [r["record_id"] for r in result["records"]]
        if index is not None:
            if type(index) is not int or not 1 <= index <= len(ids):
                raise AIDBError("序号须为当前结果中从 1 开始的有效位置", "needs_clarification")
            if record_id is not None and record_id != ids[index - 1]:
                raise AIDBError("记录 ID 与结果序号不一致", "needs_clarification")
            record_id = ids[index - 1]
        if record_id not in ids:
            raise AIDBError("请明确选择当前结果中的记录", "needs_clarification")
    elif index is not None:
        raise AIDBError("序号必须同时提供当前结果引用", "needs_clarification")
    if record_id is None:
        raise AIDBError("请提供明确 ID 或结果引用及序号", "needs_clarification")
    return record_id
