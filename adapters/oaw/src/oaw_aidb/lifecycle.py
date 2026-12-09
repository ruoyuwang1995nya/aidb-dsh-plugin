"""OAW transactional lifecycle for AIDB cards (per-card storage + runtime.json)."""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

from open_agent_world.plugin_api import (
    ConflictError,
    NodeLifecycleHandler,
    NodeLifecycleTransaction,
)

from .runner import RUNTIME_CONFIG_FILE, write_runtime_config


def _runtime_fields(config: Any) -> dict[str, Any]:
    if hasattr(config, "model_dump"):
        raw = config.model_dump()
    elif isinstance(config, dict):
        raw = dict(config)
    else:
        raw = {}
    keys = (
        "api_url",
        "api_token",
        "python",
        "aidb_root",
        "default_config_path",
        "workspace_root",
        "query_timeout",
        "batch_timeout",
        "finetune_checkpoint",
        "finetune_branch",
        "finetune_output_root",
    )
    return {key: raw[key] for key in keys if key in raw and raw[key] is not None and raw[key] != ""}


class CreateAidbWorkspace(NodeLifecycleTransaction):
    def __init__(self, directory: Path, runtime_config: dict[str, Any]):
        self.directory = directory
        self.runtime_config = runtime_config
        self.created = False

    async def commit(self) -> None:
        if self.created:
            return
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.directory.mkdir()
        except FileExistsError as error:
            raise ConflictError("AIDB card storage already exists; use a new card ID") from error
        self.created = True
        write_runtime_config(self.directory, self.runtime_config)

    async def rollback(self, error: BaseException) -> None:
        if self.created:
            shutil.rmtree(self.directory, ignore_errors=True)
            self.created = False


class UpdateAidbWorkspace(NodeLifecycleTransaction):
    def __init__(self, directory: Path, runtime_config: dict[str, Any]):
        self.directory = directory
        self.runtime_config = runtime_config
        self._previous_bytes: bytes | None = None
        self._committed = False

    async def commit(self) -> None:
        if self._committed:
            return
        target = self.directory / RUNTIME_CONFIG_FILE
        if target.is_file():
            self._previous_bytes = target.read_bytes()
        write_runtime_config(self.directory, self.runtime_config)
        self._committed = True

    async def rollback(self, error: BaseException) -> None:
        if not self._committed:
            return
        target = self.directory / RUNTIME_CONFIG_FILE
        if self._previous_bytes is not None:
            target.write_bytes(self._previous_bytes)
        else:
            target.unlink(missing_ok=True)
        self._committed = False


class DeleteAidbWorkspace(NodeLifecycleTransaction):
    def __init__(self, directory: Path):
        self.directory = directory

    async def finalize(self) -> None:
        # Remove only plugin-managed runtime.json and .aidb-sessions inside the card's own storage_path.
        (self.directory / RUNTIME_CONFIG_FILE).unlink(missing_ok=True)
        sessions_dir = self.directory / ".aidb-sessions"
        if sessions_dir.is_dir():
            shutil.rmtree(sessions_dir, ignore_errors=True)
        if self.directory.is_dir() and not any(self.directory.iterdir()):
            self.directory.rmdir()


class AidbLifecycle(NodeLifecycleHandler):
    async def prepare_create(self, context, node, request):
        return CreateAidbWorkspace(
            context.resources.node_storage_path(node.id),
            _runtime_fields(node.config),
        )

    async def prepare_update(self, context, current, updated, request):
        return UpdateAidbWorkspace(
            context.resources.node_storage_path(updated.id),
            _runtime_fields(updated.config),
        )

    async def prepare_delete(self, context, node):
        return DeleteAidbWorkspace(context.resources.node_storage_path(node.id))

    async def on_startup(self, context, node):
        storage_path = context.resources.node_storage_path(node.id)
        storage_path.mkdir(parents=True, exist_ok=True)
        write_runtime_config(storage_path, _runtime_fields(node.config))
        if node.status != "available":
            context.nodes.update_status(node.id, "available")
