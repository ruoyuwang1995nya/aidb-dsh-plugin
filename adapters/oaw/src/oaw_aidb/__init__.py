"""AI-Ready Materials Database (AIDB) Pack for Open Agent World.

Thin OAW host adapter wrapping the decoupled core under ``oaw_aidb/core/``.
"""
from __future__ import annotations

from importlib.resources import files
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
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


class AidbConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    status: Literal["available", "error"] = "available"
    description: str = Field(
        default="",
        max_length=2000,
        json_schema_extra={"agentReadable": True, "agentWritable": True},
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


def _make_resource_handler(action_key: str, core_op: str, model: type[BaseModel]):
    def handler(resource, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            validated = model.model_validate(arguments or {}).model_dump(exclude_none=True)
        except ValidationError as exc:
            details = [
                f"{'.'.join(map(str, error['loc'])) or 'arguments'}: {error['msg']}"
                for error in exc.errors(include_input=False, include_context=False, include_url=False)
            ]
            message = public_result("Invalid AIDB arguments. " + "; ".join(details), resource.storage_path)
            raise ResourceValidationError(message) from None
        effective_op = core_op
        if action_key == "archive":
            if validated.get("parent_directory") or validated.get("directories"):
                effective_op = "archive_batch"
                validated.pop("directory", None)
            elif validated.get("directory"):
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
        return runner.execute_operation(resource, effective_op, validated)

    return handler


class AidbPlugin:
    descriptor = PluginDescriptor(
        id=PREFIX,
        version="0.1.8",
        plugin_api_version="1.27",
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
                return await context.node_resource_action(capability, action, arguments)

            registration.register_capability(
                CapabilityDefinition(
                    kind=kind,
                    tool_name=tool_name,
                    description=description,
                    input_schema=model.model_json_schema(),
                ),
                invoke,
            )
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
