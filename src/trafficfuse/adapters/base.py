"""Shared adapter contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(slots=True)
class ConversionOptions:
    sync_tolerance_ns: int = 50_000_000
    materialize_media: bool = False
    dry_run: bool = False
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class InspectionResult:
    dataset: str
    source: str
    counts: dict[str, int] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class DatasetAdapter(Protocol):
    name: str

    def inspect(self, source: Path | str) -> InspectionResult: ...

    def convert(
        self, source: Path | str, destination: Path | str, options: ConversionOptions
    ) -> Path: ...
