"""Consistency checks for V2X-Radar-I detection and fusion outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _read_table(root: Path, name: str) -> pd.DataFrame:
    path = root / "tables" / name
    if not path.is_file():
        raise FileNotFoundError(f"required output table not found: {path}")
    return pd.read_parquet(path)


def _frame_keys(table: pd.DataFrame, name: str) -> set[tuple[str, str]]:
    required = {"scene_id", "frame_id"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")
    keys = list(zip(table["scene_id"].astype(str), table["frame_id"].astype(str), strict=True))
    if len(keys) != len(set(keys)):
        raise ValueError(f"{name} contains duplicate frame rows")
    return set(keys)


def _load_metrics(root: Path) -> dict[str, Any] | None:
    path = root / "metrics.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_metric(aggregate: dict[str, Any], name: str, actual: int) -> None:
    if name in aggregate and int(aggregate[name]) != actual:
        raise ValueError(f"aggregate {name}={aggregate[name]} does not match table value {actual}")


def validate_v2x_outputs(
    detection_dir: Path | str,
    fusion_dir: Path | str,
    *,
    expected_frames: int,
) -> dict[str, Any]:
    """Validate frame alignment, deployable target fields, and aggregate counts."""
    detection_root = Path(detection_dir).resolve()
    fusion_root = Path(fusion_dir).resolve()
    detection_frames = _read_table(detection_root, "detection_frames.parquet")
    fusion_frames = _read_table(fusion_root, "frame_metrics.parquet")
    targets = _read_table(fusion_root, "fused_targets.parquet")

    detection_keys = _frame_keys(detection_frames, "detection_frames")
    fusion_keys = _frame_keys(fusion_frames, "frame_metrics")
    if detection_keys != fusion_keys:
        missing = sorted(detection_keys - fusion_keys)
        extra = sorted(fusion_keys - detection_keys)
        raise ValueError(
            f"detection/fusion frame mismatch: missing={missing[:3]}, extra={extra[:3]}"
        )
    if len(detection_keys) != expected_frames:
        raise ValueError(f"expected {expected_frames} frames, found {len(detection_keys)}")

    detection_metrics = _load_metrics(detection_root)
    fusion_metrics = _load_metrics(fusion_root)
    for payload, label in ((detection_metrics, "detection"), (fusion_metrics, "fusion")):
        if payload is None:
            continue
        metric_frames = int(payload["aggregate"]["frames"])
        if metric_frames != expected_frames:
            raise ValueError(
                f"{label} metrics report {metric_frames} frames, expected {expected_frames}"
            )

    forbidden = sorted(
        column
        for column in targets.columns
        if "ground_truth" in column or column in {"is_correct", "det_id"}
    )
    if forbidden:
        raise ValueError(f"deployment targets contain truth-only columns: {forbidden}")

    required_target_columns = {
        "scene_id",
        "frame_id",
        "fusion_status",
        "coordinate_frame",
        "x",
        "y",
        "z",
        "cluster_id",
    }
    missing_columns = required_target_columns - set(targets.columns)
    if missing_columns:
        raise ValueError(f"fused_targets is missing columns: {sorted(missing_columns)}")
    target_keys = set(
        zip(targets["scene_id"].astype(str), targets["frame_id"].astype(str), strict=True)
    )
    if not target_keys <= fusion_keys:
        raise ValueError("fused_targets contains frames outside the validated split")
    coordinate_frames = set(targets["coordinate_frame"].dropna().unique())
    if coordinate_frames and coordinate_frames != {"camera_device"}:
        raise ValueError("all fused targets must use camera_device coordinates")

    fused = targets[targets["fusion_status"] == "fused"]
    vision_only = targets[targets["fusion_status"] == "vision_only"]
    unknown_statuses = set(targets["fusion_status"].dropna().unique()) - {
        "fused",
        "vision_only",
    }
    if unknown_statuses:
        raise ValueError(f"unknown fusion statuses: {sorted(unknown_statuses)}")
    if fused[["x", "y", "z", "cluster_id"]].isna().any(axis=None):
        raise ValueError("fused targets must have coordinates and a cluster_id")
    if not np.isfinite(fused[["x", "y", "z"]].to_numpy(dtype=float)).all():
        raise ValueError("fused target coordinates must be finite")
    if vision_only[["x", "y", "z", "cluster_id"]].notna().any(axis=None):
        raise ValueError("vision-only targets cannot contain radar coordinates or a cluster_id")

    expected_targets = int(detection_frames["detection_count"].sum())
    if len(targets) != expected_targets:
        raise ValueError(f"expected {expected_targets} target rows, found {len(targets)}")

    if detection_metrics is not None:
        aggregate = detection_metrics["aggregate"]
        _assert_metric(aggregate, "detections", expected_targets)
        for name in ("detector_tp", "detector_fp", "detector_fn", "supported_truth"):
            if name in detection_frames:
                _assert_metric(aggregate, name, int(detection_frames[name].sum()))
    if fusion_metrics is not None:
        aggregate = fusion_metrics["aggregate"]
        _assert_metric(aggregate, "detections", expected_targets)
        _assert_metric(aggregate, "fused_targets", len(fused))
        _assert_metric(aggregate, "vision_only_targets", len(vision_only))
        additive = (
            "detector_tp",
            "detector_fp",
            "detector_fn",
            "cluster_tp",
            "cluster_fp",
            "cluster_fn",
            "association_tp",
            "association_fp",
            "association_fn",
            "clusters",
            "fused_targets",
            "vision_only_targets",
            "radar_only_clusters",
            "truth_targets_without_radar",
        )
        for name in additive:
            if name in fusion_frames:
                _assert_metric(aggregate, name, int(fusion_frames[name].sum()))
        if "clusters" in aggregate:
            clusters = _read_table(fusion_root, "radar_clusters.parquet")
            _assert_metric(aggregate, "clusters", len(clusters))
        if "fused_targets" in aggregate:
            associations = _read_table(fusion_root, "associations.parquet")
            _assert_metric(aggregate, "fused_targets", len(associations))

    return {
        "status": "passed",
        "frames": len(fusion_keys),
        "targets": len(targets),
        "fused_targets": len(fused),
        "vision_only_targets": len(vision_only),
        "coordinate_frame": "camera_device",
    }
