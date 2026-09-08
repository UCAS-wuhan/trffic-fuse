"""Validated loading for detector prediction caches."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from trafficfuse.detection.base import Detection

DETECTION_COLUMNS = [
    "scene_id",
    "frame_id",
    "camera_timestamp_ns",
    "detection_index",
    "bbox_xyxy",
    "detector_class_id",
    "detector_class_name",
    "class_id",
    "class_name",
    "confidence",
    "model_name",
    "model_sha256",
]

FRAME_COLUMNS = [
    "scene_id",
    "frame_id",
    "camera_timestamp_ns",
    "image_path",
    "detection_count",
    "detector_tp",
    "detector_fp",
    "detector_fn",
    "detector_mean_matched_iou",
    "supported_truth",
    "unsupported_truth",
    "ignored_placeholder_truth",
    "ignored_unknown_truth",
]

MATCH_COLUMNS = [
    "scene_id",
    "frame_id",
    "detection_index",
    "ground_truth_det_id",
    "iou",
]


def _cache_root(cache_dir: Path | str) -> Path:
    root = Path(cache_dir)
    return root.parent.parent if root.is_file() else root


def load_detection_metadata(cache_dir: Path | str) -> dict[str, object]:
    root = _cache_root(cache_dir)
    metadata_path = root / "dataset.yaml"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"detection cache metadata not found: {metadata_path}")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("name") != "v2x-radar-i-vision-detections":
        raise ValueError("not a V2X-Radar-I detection cache")
    runtime = metadata.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("detection cache runtime metadata is missing")
    return metadata


def _read_table(path: Path, required_columns: list[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"detection cache table not found: {path}")
    table = pd.read_parquet(path)
    missing = set(required_columns) - set(table.columns)
    if missing:
        raise ValueError(f"detection cache table {path.name} missing columns: {sorted(missing)}")
    return table


def load_detection_cache(
    cache_dir: Path | str, expected_frames: list[Any]
) -> dict[tuple[str, str], tuple[Detection, ...]]:
    root = _cache_root(cache_dir)
    metadata = load_detection_metadata(root)
    if expected_frames:
        expected_source = expected_frames[0].camera_path.parents[2].resolve()
        if Path(metadata.get("source", "")).resolve() != expected_source:
            raise ValueError("detection cache source dataset identity mismatch")
    frame_table = _read_table(root / "tables/detection_frames.parquet", FRAME_COLUMNS)
    detection_table = _read_table(root / "tables/vision_detections.parquet", DETECTION_COLUMNS)
    if frame_table.duplicated(["scene_id", "frame_id"]).any():
        raise ValueError("duplicate frame keys in detection cache")
    expected_keys = {(frame.scene_id, str(frame.frame_id)) for frame in expected_frames}
    cached_keys = {
        (str(row.scene_id), str(row.frame_id)) for row in frame_table.itertuples(index=False)
    }
    if not expected_keys.issubset(cached_keys):
        missing = sorted(expected_keys - cached_keys)
        raise ValueError(f"detection cache frame coverage mismatch: missing={missing}")
    grouped: dict[tuple[str, str], list[Detection]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    for row in detection_table.itertuples(index=False):
        key = (str(row.scene_id), str(row.frame_id))
        unique_key = (*key, int(row.detection_index))
        if unique_key in seen:
            raise ValueError(f"duplicate detection_index in cache: {unique_key}")
        seen.add(unique_key)
        if key not in expected_keys:
            continue
        bbox_value = row.bbox_xyxy
        bbox = json.loads(bbox_value) if isinstance(bbox_value, str) else bbox_value
        grouped[key].append(
            Detection(
                int(row.detection_index),
                tuple(float(value) for value in bbox),
                int(row.detector_class_id),
                str(row.detector_class_name),
                int(row.class_id),
                str(row.class_name),
                float(row.confidence),
            )
        )
    frame_counts = {
        (str(row.scene_id), str(row.frame_id)): int(row.detection_count)
        for row in frame_table.itertuples(index=False)
    }
    result = {}
    for key in sorted(expected_keys):
        detections = tuple(sorted(grouped[key], key=lambda item: item.detection_index))
        if len(detections) != frame_counts[key]:
            raise ValueError(
                f"detection count mismatch for {key}: "
                f"frame table={frame_counts[key]}, rows={len(detections)}"
            )
        result[key] = detections
    return result


def load_detection_frame_rows(
    cache_dir: Path | str, expected_frames: list[Any]
) -> dict[tuple[str, str], dict[str, object]]:
    root = _cache_root(cache_dir)
    table = _read_table(root / "tables/detection_frames.parquet", FRAME_COLUMNS)
    expected_keys = {(frame.scene_id, str(frame.frame_id)) for frame in expected_frames}
    result = {
        (str(row.scene_id), str(row.frame_id)): row._asdict()
        for row in table.itertuples(index=False)
        if (str(row.scene_id), str(row.frame_id)) in expected_keys
    }
    if set(result) != expected_keys:
        raise ValueError("detection cache frame coverage mismatch")
    return result


def load_detection_matches(
    cache_dir: Path | str,
) -> dict[tuple[str, str, int], int]:
    root = _cache_root(cache_dir)
    table = _read_table(root / "tables/detection_matches.parquet", MATCH_COLUMNS)
    result: dict[tuple[str, str, int], int] = {}
    for row in table.itertuples(index=False):
        key = (str(row.scene_id), str(row.frame_id), int(row.detection_index))
        if key in result:
            raise ValueError(f"duplicate detection match key: {key}")
        result[key] = int(row.ground_truth_det_id)
    return result
