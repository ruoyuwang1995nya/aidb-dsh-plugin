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
    model_config = ConfigDict(extra="forbid")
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
        description="Optional default read-only AIDB YAML config path.",
    )
    workspace_root: str = Field(
        default="",
        max_length=4096,
        description="Optional workspace directory override; defaults to the card's managed storage path.",
    )
    query_timeout: float = Field(default=60.0, gt=0.0, le=3600.0)
    batch_timeout: float = Field(default=600.0, gt=0.0, le=7200.0)
    finetune_checkpoint: str = Field(default="", max_length=4096)
    finetune_branch: str = Field(default="", max_length=256)
    finetune_output_root: str = Field(default="", max_length=4096)


# (action_key, core_operation, pydantic_model, tool_name, description)
_OPERATIONS: tuple[tuple[str, str, type[BaseModel], str, str], ...] = (
    (
        "bind",
        "bind",
        schemas.BindInput,
        "aidb_bind",
        "Inspect binding and read/archive/finetune readiness without arguments, or pass an external YAML path to explicitly select a database.",
    ),
    (
        "query",
        "query",
        schemas.QueryInput,
        "aidb_query",
        "Query the bound or configured default AIDB database by formula, elements, domain, functional, tags, or properties. Returns a persistent result reference and bounded preview.",
    ),
    (
        "result",
        "result",
        schemas.ResultInput,
        "aidb_result",
        "Read one summary page of a persistent query result owned by this session and current binding.",
    ),
    (
        "detail",
        "detail",
        schemas.DetailInput,
        "aidb_detail",
        "Fresh unique read of one record by explicit record_id or 1-based index in a current result.",
    ),
    (
        "archive_vasp",
        "archive",
        schemas.ArchiveVaspInput,
        "aidb_archive_vasp",
        "Archive one existing VASP result directory after verifying vasprun.xml/OUTCAR pairing and convergence, then independently reading back by ID. Does not run calculations.",
    ),
    (
        "archive_batch",
        "archive_batch",
        schemas.ArchiveBatchInput,
        "aidb_archive_batch",
        "Archive 1–100 explicitly supplied VASP directories and return per-item verified receipts. Does not run calculations.",
    ),
    (
        "archive_batch_receipt",
        "archive_batch_receipt",
        schemas.ArchiveBatchReceiptInput,
        "aidb_archive_batch_receipt",
        "Read a bounded owned batch receipt, or omit batch_id to list current-binding recovery candidates.",
    ),
    (
        "archive_batch_retry",
        "archive_batch_retry",
        schemas.ArchiveBatchRetryInput,
        "aidb_archive_batch_retry",
        "Explicitly retry unresolved items from an existing batch while preserving verified successful items.",
    ),
    (
        "record_vasp_task",
        "record_vasp_task",
        schemas.RecordVaspTaskInput,
        "aidb_record_vasp_task",
        "Idempotently record an upstream VASP task snapshot and archive paired outputs on succeeded terminal state.",
    ),
    (
        "export",
        "export",
        schemas.ExportInput,
        "aidb_export",
        "Fresh-read a record and export persistent extxyz, poscar, html, or temperature artifacts.",
    ),
    (
        "prepare_finetune",
        "prepare_finetune",
        schemas.PrepareFinetuneInput,
        "aidb_prepare_finetune",
        "Prepare DPA finetuning datasets for a domain with SHA-256 verified sources and an immutable plan. Does not start training.",
    ),
    (
        "confirm_finetune",
        "confirm_finetune",
        schemas.ConfirmFinetuneInput,
        "aidb_confirm_finetune",
        "Verify binding and SHA-256 integrity of the latest owned finetune plan and return the launch command. Does not start training.",
    ),
)

_READ_ACTIONS = ("bind", "query", "result", "detail", "export")
_WRITE_ACTIONS = _READ_ACTIONS + (
    "archive_vasp",
    "archive_batch",
    "archive_batch_receipt",
    "archive_batch_retry",
    "record_vasp_task",
)
_MANAGE_ACTIONS = _WRITE_ACTIONS + ("prepare_finetune", "confirm_finetune")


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
        if action_key == "result":
            validated["summary"] = True
        return runner.execute_operation(resource, core_op, validated)

    return handler


class AidbPlugin:
    descriptor = PluginDescriptor(
        id=PREFIX,
        version="0.1.7",
        plugin_api_version="1.27",
        name="AI-Ready Materials Database",
        description="Query, inspect, archive VASP results, export structures, and prepare DPA finetune plans.",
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
                description="AI-Ready Materials Calculation Database (VASP archive, query, export, DPA finetune prep)",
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
                    "Deleting this AIDB card removes its session state and cached receipts. "
                    "External database files referenced by YAML configuration are not deleted."
                ),
                frontend={"preview": "preview", "body": "aidb", "workspace": "aidb"},
                surfaces={"preview": True, "inspector": True, "workspace": True},
            )
        )

        for access, label, short_label, granted, sensitive in (
            ("read", "AIDB read & export", "read", _READ_ACTIONS, False),
            ("write", "AIDB archive & query", "archive", _WRITE_ACTIONS, False),
            ("manage", "AIDB full (incl. finetune prep)", "manage", _MANAGE_ACTIONS, True),
        ):
            registration.register_relationship(
                RelationshipDefinition(
                    id=f"{PREFIX}.{access}",
                    label=label,
                    short_label=short_label,
                    description=(
                        "Can bind, query, inspect details, and export records."
                        if access == "read"
                        else "Can query, export, and archive verified VASP outputs into the bound AIDB."
                        if access == "write"
                        else "Full AIDB access including DPA finetuning dataset preparation and plan confirmation."
                    ),
                    source_traits=frozenset({"core.agent"}),
                    target_types=frozenset({PREFIX}),
                    canvas_requires_confirmation=sensitive,
                    capabilities=tuple(CapabilityGrantDefinition(f"{PREFIX}.{item}") for item in granted),
                )
            )

        registration.register_pack(
            PackDefinition(
                id=f"{PREFIX}.default",
                name="AI-Ready Materials Database",
                description="Materials calculation database tools: query, VASP archive, export, and DPA finetune preparation.",
                cards=(PREFIX,),
                accent_color="#2e7d6b",
            )
        )


def create_plugin() -> AidbPlugin:
    return AidbPlugin()
