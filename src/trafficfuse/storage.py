"""Canonical dataset storage with atomic publication semantics."""

from __future__ import annotations

import json
import shutil
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


def _json_default(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"cannot JSON encode {type(value).__name__}")


def record_to_mapping(record: Any) -> dict[str, Any]:
    if is_dataclass(record) and not isinstance(record, type):
        return asdict(record)
    if isinstance(record, Mapping):
        return dict(record)
    raise TypeError("records must be dataclass instances or mappings")


def _parquet_safe_row(record: Any) -> dict[str, Any]:
    row = record_to_mapping(record)
    for key, value in tuple(row.items()):
        if isinstance(value, Enum):
            row[key] = value.value
        elif isinstance(value, (list, dict, tuple)):
            row[key] = json.dumps(value, ensure_ascii=False, default=_json_default, sort_keys=True)
    return row


def write_records_parquet(path: Path | str, records: Iterable[Any]) -> int:
    """Write records to Parquet and return the number written."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [_parquet_safe_row(record) for record in records]
    pd.DataFrame(rows).to_parquet(destination, index=False)
    return len(rows)


def write_records_parquet_stream(
    path: Path | str, records: Iterable[Any], batch_size: int = 20_000
) -> int:
    """Write a large record iterable without retaining the whole table in memory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    batch: list[dict[str, Any]] = []
    parquet_writer: pq.ParquetWriter | None = None
    count = 0
    try:
        for record in records:
            batch.append(_parquet_safe_row(record))
            if len(batch) < batch_size:
                continue
            table = pa.Table.from_pylist(
                batch, schema=parquet_writer.schema if parquet_writer else None
            )
            parquet_writer = parquet_writer or pq.ParquetWriter(destination, table.schema)
            parquet_writer.write_table(table)
            count += len(batch)
            batch.clear()
        if batch:
            table = pa.Table.from_pylist(
                batch, schema=parquet_writer.schema if parquet_writer else None
            )
            parquet_writer = parquet_writer or pq.ParquetWriter(destination, table.schema)
            parquet_writer.write_table(table)
            count += len(batch)
        if parquet_writer is None:
            pd.DataFrame().to_parquet(destination, index=False)
    finally:
        if parquet_writer is not None:
            parquet_writer.close()
    return count


def write_frame_jsonl(path: Path | str, targets: Iterable[Mapping[str, Any]]) -> int:
    """Write target records grouped into deterministic per-frame JSON messages."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, int | None], list[dict[str, Any]]] = defaultdict(list)
    for target in targets:
        row = dict(target)
        key = (str(row.pop("device_id")), row.pop("timestamp_ns", None))
        grouped[key].append(row)
    with destination.open("w", encoding="utf-8") as stream:
        for (device_id, timestamp_ns), frame_targets in sorted(
            grouped.items(), key=lambda item: (item[0][0], item[0][1] or -1)
        ):
            payload = {
                "device_id": device_id,
                "timestamp_ns": timestamp_ns,
                "coordinate_frame": "camera_device",
                "targets": frame_targets,
            }
            stream.write(json.dumps(payload, ensure_ascii=False, default=_json_default) + "\n")
    return len(grouped)


class CanonicalDatasetWriter:
    """Build a dataset in a sibling staging directory and atomically publish it."""

    def __init__(self, destination: Path | str):
        self.destination = Path(destination).resolve()
        if self.destination.exists():
            raise FileExistsError(f"destination already exists: {self.destination}")
        self.staging = self.destination.parent / f".{self.destination.name}.tmp-{uuid.uuid4().hex}"
        self.staging.mkdir(parents=True)

    def path(self, relative_path: Path | str) -> Path:
        result = (self.staging / relative_path).resolve()
        if self.staging not in result.parents and result != self.staging:
            raise ValueError("relative path escapes dataset staging directory")
        result.parent.mkdir(parents=True, exist_ok=True)
        return result

    def write_yaml(self, relative_path: Path | str, payload: Mapping[str, Any]) -> Path:
        path = self.path(relative_path)
        with path.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(dict(payload), stream, allow_unicode=True, sort_keys=False)
        return path

    def write_json(self, relative_path: Path | str, payload: Mapping[str, Any]) -> Path:
        path = self.path(relative_path)
        with path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, default=_json_default)
        return path

    def __enter__(self) -> CanonicalDatasetWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        if exc_type is not None:
            shutil.rmtree(self.staging, ignore_errors=True)
            return False
        self.staging.replace(self.destination)
        return False
