"""Company-oriented target-level JSONL export."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def _nullable(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _json_list(value: Any) -> list[Any]:
    value = _nullable(value)
    if value is None:
        return []
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"expected a JSON list, got {type(value).__name__}")
    return [_nullable(item) for item in value]


def export_company_targets(
    path: Path | str,
    targets: Iterable[Mapping[str, Any]],
    *,
    frames: Iterable[Mapping[str, Any]] | None = None,
    allow_source_coordinates: bool = False,
) -> int:
    group_metadata: dict[tuple[str, str | None, str | None, Any], dict[str, Any]] = {}
    grouped: dict[tuple[str, str | None, str | None, Any], list[dict[str, Any]]] = defaultdict(
        list
    )
    for source_frame in frames or ():
        frame = dict(source_frame)
        device_id = str(frame.get("device_id", "image_2"))
        scene_id = _nullable(frame.get("scene_id"))
        frame_id = _nullable(frame.get("frame_id"))
        timestamp_ns = _nullable(frame.get("timestamp_ns"))
        if frame_id is None and timestamp_ns is None:
            raise ValueError("company export frame requires frame_id or timestamp_ns")
        coordinate_frame = frame.get("coordinate_frame", "camera_device")
        key = (device_id, scene_id, frame_id, timestamp_ns)
        grouped[key]
        group_metadata[key] = {
            "device_id": device_id,
            "scene_id": scene_id,
            "frame_id": frame_id,
            "timestamp_ns": timestamp_ns,
            "camera_timestamp_ns": _nullable(frame.get("camera_timestamp_ns")),
            "radar_timestamp_ns": _nullable(frame.get("radar_timestamp_ns")),
            "coordinate_frame": coordinate_frame,
        }
    for source in targets:
        row = dict(source)
        coordinate_frame = row.get("coordinate_frame")
        if coordinate_frame != "camera_device" and not allow_source_coordinates:
            raise ValueError("company export requires camera_device coordinates")
        device_id = str(row.get("device_id"))
        scene_id = _nullable(row.get("scene_id"))
        frame_id = _nullable(row.get("frame_id"))
        timestamp_ns = _nullable(row.get("timestamp_ns"))
        if frame_id is None and timestamp_ns is None:
            raise ValueError("company export requires frame_id or timestamp_ns")
        key = (device_id, scene_id, frame_id, timestamp_ns)
        group_metadata[key] = {
            "device_id": device_id,
            "scene_id": scene_id,
            "frame_id": frame_id,
            "timestamp_ns": timestamp_ns,
            "camera_timestamp_ns": _nullable(row.get("camera_timestamp_ns")),
            "radar_timestamp_ns": _nullable(row.get("radar_timestamp_ns")),
            "coordinate_frame": coordinate_frame,
        }
        cluster_id = _nullable(row.get("cluster_id"))
        grouped[key].append(
            {
                "object_id": _nullable(row.get("object_id")),
                "track_id": _nullable(row.get("track_id")),
                "class_id": _nullable(row.get("class_id")),
                "class_name": row.get("class_name", "unknown"),
                "bbox_xyxy": _json_list(row.get("bbox_xyxy")),
                "detector_confidence": _nullable(row.get("detector_confidence")),
                "association_anchor_kind": _nullable(
                    row.get("association_anchor_kind")
                ),
                "association_anchor_uv": _json_list(row.get("association_anchor_uv")),
                "position": {axis: _nullable(row.get(axis)) for axis in ("x", "y", "z")},
                "radial_velocity": _nullable(row.get("radial_velocity")),
                "cluster_id": int(cluster_id) if cluster_id is not None else None,
                "point_indices": _json_list(row.get("point_indices")),
                "model_name": _nullable(row.get("model_name")),
                "model_sha256": _nullable(row.get("model_sha256")),
                "fusion_status": _nullable(row.get("fusion_status")),
                "coordinate_frame": coordinate_frame,
                "source": row.get("source"),
                "quality_flags": _json_list(row.get("quality_flags")),
            }
        )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        for key in sorted(grouped, key=lambda item: tuple(repr(value) for value in item)):
            rows = grouped[key]
            metadata = group_metadata[key]
            payload = {
                **metadata,
                "non_production": metadata["coordinate_frame"] != "camera_device",
                "targets": rows,
            }
            stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    return len(grouped)
