"""AI-Ready Materials Database (AIDB) Pack for Open Agent World.

Thin OAW host adapter wrapping the decoupled core under ``oaw_aidb/core/``.
"""
from __future__ import annotations

import base64
from importlib.resources import files
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import open_agent_world.plugin_api as _oaw_plugin_api
from open_agent_world.plugin_api import (
    CapabilityDefinition,
    CapabilityGrantDefinition,
    NodeResourceAction,
    NodeTypeDefinition,
    PackDefinition,
    PluginAsset,
    PluginDescriptor,
    RelationshipDefinition,
    ResourceValidationError,
)

from . import runner, schemas
from .readiness import public_result
from .lifecycle import AidbLifecycle

PREFIX = "science.aidb"
_CapabilitySelector = getattr(_oaw_plugin_api, "CapabilitySelector", None)
_SANDBOX_SELECTOR = (
    _CapabilitySelector(
        parameter="sandbox",
        argument="sandbox_id",
        capability_kinds=frozenset({"sandbox.execute"}),
        target_traits=frozenset({"core.sandbox"}),
        required=False,
    )
    if _CapabilitySelector is not None
    else None
)
_VASP_REQUIRED_NAMES = ("vasprun.xml", "vasprun.xml.gz")
_VASP_OPTIONAL_NAMES = (
    "OUTCAR", "OUTCAR.gz",
    "INCAR", "INCAR.gz",
    "POSCAR", "POSCAR.gz",
    "KPOINTS", "KPOINTS.gz",
)


class AidbConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    status: Literal["available", "error"] = "available"
    description: str = Field(
        default="",
        max_length=2000,
        json_schema_extra={"agentReadable": True, "agentWritable": True},
    )
    api_url: str = Field(
        default="",
        max_length=4096,
        description="Remote AIDB HTTP API base URL (falls back to OAW_AIDB_API_URL).",
    )
    api_token: str = Field(
        default="",
        max_length=4096,
        description="Bearer token for remote AIDB HTTP API (falls back to OAW_AIDB_API_TOKEN).",
    )
    python: str = Field(
        default="",
        max_length=4096,
        description="Absolute path to the Python 3.12 scientific environment interpreter.",
    )
    default_config_path: str = Field(
        default="",
        max_length=4096,
        description="PostgreSQL AIDB YAML config path (falls back to OAW_AIDB_DEFAULT_CONFIG_PATH).",
    )
    workspace_root: str = Field(
        default="",
        max_length=4096,
        description="Optional workspace directory override; defaults to the card's managed storage path.",
    )
    query_timeout: float = Field(default=60.0, gt=0.0, le=3600.0)
    batch_timeout: float = Field(default=600.0, gt=0.0, le=7200.0)


# (action_key, core_operation, pydantic_model, tool_name, description)
_OPERATIONS: tuple[tuple[str, str, type[BaseModel], str, str], ...] = (
    (
        "query",
        "query",
        schemas.QueryInput,
        "aidb_query",
        "Query DFT records in PostgreSQL by formula, elements, functional, source_id, or properties. Empty conditions list recent records.",
    ),
    (
        "detail",
        "detail",
        schemas.DetailInput,
        "aidb_detail",
        "Read one DFT record by record_id (or result_id + 1-based index), including structure, energy, forces, stress, and calculation parameters.",
    ),
    (
        "archive",
        "archive",
        schemas.ArchiveInput,
        "aidb_archive",
        "Archive VASP DFT results from one directory, a list of directories, or a parent directory containing vasprun.xml(.gz) subdirectories into PostgreSQL.",
    ),
    (
        "export",
        "export",
        schemas.ExportInput,
        "aidb_export",
        "Export a stored DFT record as extxyz and/or POSCAR files in the workspace.",
    ),
)

_READ_ACTIONS = ("query", "detail", "export")
_WRITE_ACTIONS = _READ_ACTIONS + ("archive",)


def _normalize_rel_dir(raw: str) -> str:
    cleaned = raw.replace("\\", "/").strip().strip("/")
    if cleaned in ("", "."):
        return ""
    rel = PurePosixPath(cleaned)
    if rel.is_absolute() or ".." in rel.parts:
        raise ResourceValidationError(f"Invalid relative directory path: {raw!r}")
    return rel.as_posix()


async def _collect_sandbox_vasp_files(
    context: Any,
    capability: Any,
    sandbox_id: str,
    arguments: dict[str, Any],
) -> list[dict[str, str]]:
    """Read VASP output files from an authorized OAW Sandbox workspace."""
    raw_dirs: list[str] = []
    if isinstance(arguments.get("directory"), str) and arguments["directory"].strip():
        raw_dirs.append(arguments["directory"])
    if isinstance(arguments.get("directories"), list):
        raw_dirs.extend(str(item) for item in arguments["directories"] if isinstance(item, str) and item.strip())
    if not raw_dirs and isinstance(arguments.get("parent_directory"), str) and arguments["parent_directory"].strip():
        raw_dirs.append(arguments["parent_directory"])

    uploaded: list[dict[str, str]] = []
    for raw_dir in raw_dirs:
        rel_dir = _normalize_rel_dir(raw_dir)
        prefix = f"{rel_dir}/" if rel_dir else ""
        found_vasprun = False
        for name in _VASP_REQUIRED_NAMES:
            rel_path = f"{prefix}{name}"
            try:
                data = await context.read_sandbox_workspace_file(capability, sandbox_id, rel_path)
            except Exception:
                continue
            found_vasprun = True
            uploaded.append({"filename": rel_path, "content_b64": base64.b64encode(data).decode("ascii")})
            break
        if not found_vasprun:
            continue
        for name in _VASP_OPTIONAL_NAMES:
            rel_path = f"{prefix}{name}"
            try:
                data = await context.read_sandbox_workspace_file(capability, sandbox_id, rel_path)
            except Exception:
                continue
            uploaded.append({"filename": rel_path, "content_b64": base64.b64encode(data).decode("ascii")})
    return uploaded


def _make_resource_handler(action_key: str, core_op: str, model: type[BaseModel]):
    def handler(resource, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_args = dict(arguments or {})
        uploaded_files = raw_args.pop("_uploaded_files", None)
        raw_args.pop("sandbox_id", None)
        try:
            validated = model.model_validate(raw_args).model_dump(exclude_none=True)
        except ValidationError as exc:
            details = [
                f"{'.'.join(map(str, error['loc'])) or 'arguments'}: {error['msg']}"
                for error in exc.errors(include_input=False, include_context=False, include_url=False)
            ]
            message = public_result("Invalid AIDB arguments. " + "; ".join(details), resource.storage_path)
            raise ResourceValidationError(message) from None
        effective_op = core_op
        api_url, _, _, _ = runner.resolve_api_config(resource.storage_path)
        if action_key == "archive":
            if validated.get("parent_directory") or validated.get("directories"):
                effective_op = "archive_batch"
                validated.pop("directory", None)
            elif validated.get("directory"):
                if not api_url:
                    _, workspace = runner.resolve_runtime(resource.storage_path)
                    from pathlib import Path
                    candidate = (Path(workspace) / validated["directory"]).resolve()
                    if (candidate.is_dir() and candidate.is_relative_to(Path(workspace))
                            and not (candidate / "vasprun.xml").is_file()
                            and not (candidate / "vasprun.xml.gz").is_file()):
                        effective_op = "archive_batch"
                        validated = {"parent_directory": validated["directory"]}
            else:
                raise ResourceValidationError("Provide directory, directories, or parent_directory.")
            if uploaded_files is not None:
                validated["_uploaded_files"] = uploaded_files
        return runner.execute_operation(resource, effective_op, validated)

    return handler


class AidbPlugin:
    descriptor = PluginDescriptor(
        id=PREFIX,
        version="0.1.9",
        plugin_api_version="1.41",
        name="AI-Ready Materials Database",
        description="Store, query, inspect, and export VASP DFT calculation data in PostgreSQL.",
    )

    def register(self, registration) -> None:
        registration.register_asset(
            PluginAsset(
                id="aidb",
                media_type="image/svg+xml",
                content=files(__package__).joinpath("assets/aidb.svg").read_bytes(),
            )
        )

        actions: dict[str, NodeResourceAction] = {
            "status": NodeResourceAction(runner.inspect_status),
        }

        for action_key, core_op, model, tool_name, description in _OPERATIONS:
            kind = f"{PREFIX}.{action_key}"

            async def invoke(context, capability, arguments, action=action_key):
                forwarded = dict(arguments or {})
                sandbox_id = forwarded.pop("sandbox_id", None)
                if action == "archive" and sandbox_id and hasattr(context, "read_sandbox_workspace_file"):
                    uploaded = await _collect_sandbox_vasp_files(context, capability, sandbox_id, forwarded)
                    if uploaded:
                        forwarded["_uploaded_files"] = uploaded
                result = await context.node_resource_action(capability, action, forwarded)
                if (
                    action == "export"
                    and sandbox_id
                    and isinstance(result, dict)
                    and isinstance(result.get("files"), list)
                    and hasattr(context, "write_sandbox_workspace_file")
                ):
                    delivered = []
                    for item in result["files"]:
                        entry = dict(item)
                        content = entry.pop("content", None)
                        if isinstance(content, str) and isinstance(entry.get("filename"), str):
                            target = f"aidb-exports/{entry['filename']}"
                            await context.write_sandbox_workspace_file(
                                capability, sandbox_id, target, content.encode("utf-8")
                            )
                            entry["sandbox_path"] = target
                        delivered.append(entry)
                    result = {**result, "files": delivered}
                return result

            cap_kwargs: dict[str, Any] = {
                "kind": kind,
                "tool_name": tool_name,
                "description": description,
                "input_schema": model.model_json_schema(),
            }
            if _SANDBOX_SELECTOR is not None and action_key in ("archive", "export"):
                cap_kwargs["selectors"] = (_SANDBOX_SELECTOR,)
            registration.register_capability(CapabilityDefinition(**cap_kwargs), invoke)
            actions[action_key] = NodeResourceAction(
                _make_resource_handler(action_key, core_op, model),
                capability_kind=kind,
            )

        registration.register_node_type(
            NodeTypeDefinition(
                id=PREFIX,
                label="AIDB",
                description="AI-Ready Materials Calculation Database (PostgreSQL storage, VASP archive, query, export)",
                icon="database",
                icon_asset="aidb",
                color="#2e7d6b",
                deck_id="data",
                deck_label="Data",
                deck_icon="database",
                default_name="AIDB",
                default_size=(340, 240),
                default_status="available",
                statuses=frozenset({"available", "error"}),
                config_model=AidbConfig,
                traits=frozenset({"data.database", "science.aidb"}),
                lifecycle=AidbLifecycle(),
                resource_actions=actions,
                templateable=True,
                template_status="available",
                deletion_warning=(
                    "Deleting this AIDB card removes its local card state. "
                    "Records stored in PostgreSQL are not deleted."
                ),
                frontend={"preview": "preview", "body": "aidb", "workspace": "aidb"},
                surfaces={"preview": True, "inspector": True, "workspace": True},
            )
        )

        for access, label, short_label, granted in (
            ("read", "AIDB read & export", "read", _READ_ACTIONS),
            ("write", "AIDB archive & query", "archive", _WRITE_ACTIONS),
        ):
            registration.register_relationship(
                RelationshipDefinition(
                    id=f"{PREFIX}.{access}",
                    label=label,
                    short_label=short_label,
                    description=(
                        "Can query, inspect details, and export DFT records from PostgreSQL."
                        if access == "read"
                        else "Can query, export, and archive VASP DFT results into PostgreSQL."
                    ),
                    source_traits=frozenset({"core.agent"}),
                    target_types=frozenset({PREFIX}),
                    canvas_requires_confirmation=False,
                    capabilities=tuple(CapabilityGrantDefinition(f"{PREFIX}.{item}") for item in granted),
                )
            )

        registration.register_pack(
            PackDefinition(
                id=f"{PREFIX}.default",
                name="AI-Ready Materials Database",
                description="Store, query, inspect, and export VASP DFT calculation data in PostgreSQL.",
                cards=(PREFIX,),
                accent_color="#2e7d6b",
            )
        )


def create_plugin() -> AidbPlugin:
    return AidbPlugin()
