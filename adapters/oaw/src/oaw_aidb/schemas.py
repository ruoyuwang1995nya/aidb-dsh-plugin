"""Pydantic v2 input schemas for the minimal PostgreSQL AIDB operations exposed through OAW."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StatusInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QueryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conditions: dict[str, Any] = Field(
        default_factory=lambda: {"limit": 20},
        description=(
            "Optional filters: record_id, formula, elements, functional, calculation_type, "
            "source_dataset, source_id, has_hubbard_u, has_forces, has_stress, domain, "
            "formulas, tags, prototypes, allow_dft_u, limit. Empty object lists recent records."
        ),
    )
    deduplicate: bool = Field(default=True)


class DetailInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    record_id: str | None = Field(default=None, min_length=1, max_length=512)
    result_id: str | None = Field(default=None, min_length=1, max_length=256)
    index: int | None = Field(default=None, ge=1)


class ArchiveInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    directory: str | None = Field(
        default=None,
        min_length=1,
        max_length=4096,
        description="One workspace VASP directory containing vasprun.xml(.gz), or a parent directory to scan.",
    )
    directories: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Optional list of 1–100 workspace VASP directories.",
    )
    parent_directory: str | None = Field(
        default=None,
        min_length=1,
        max_length=4096,
        description="Optional workspace parent directory; recursively discovers subdirectories containing vasprun.xml(.gz).",
    )


class ExportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    formats: list[Literal["extxyz", "poscar"]] = Field(
        default_factory=lambda: ["extxyz"],
        min_length=1,
        description="Requested export formats: extxyz and/or poscar.",
    )
    record_id: str | None = Field(default=None, min_length=1, max_length=512)
    result_id: str | None = Field(default=None, min_length=1, max_length=256)
    index: int | None = Field(default=None, ge=1)
