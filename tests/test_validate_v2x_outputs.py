import json
from pathlib import Path

import pandas as pd
import pytest

from trafficfuse.v2x.validation import validate_v2x_outputs


def _write_outputs(root: Path, *, forbidden_column: bool = False) -> tuple[Path, Path]:
    detection = root / "detection"
    fusion = root / "fusion"
    (detection / "tables").mkdir(parents=True)
    (fusion / "tables").mkdir(parents=True)
    pd.DataFrame(
        [
            {"scene_id": "v2x-radar-i", "frame_id": "000001", "detection_count": 1},
            {"scene_id": "v2x-radar-i", "frame_id": "000002", "detection_count": 1},
        ]
    ).to_parquet(detection / "tables/detection_frames.parquet", index=False)
    pd.DataFrame(
        [
            {"scene_id": "v2x-radar-i", "frame_id": "000001"},
            {"scene_id": "v2x-radar-i", "frame_id": "000002"},
        ]
    ).to_parquet(fusion / "tables/frame_metrics.parquet", index=False)
    target = {
        "scene_id": "v2x-radar-i",
        "frame_id": "000001",
        "fusion_status": "fused",
        "coordinate_frame": "camera_device",
        "x": 1.0,
        "y": 20.0,
        "z": 0.5,
        "cluster_id": 0,
        "association_anchor_kind": "closest_point",
        "association_anchor_uv": "[10.0, 20.0]",
    }
    if forbidden_column:
        target["ground_truth_det_id"] = "leak"
    vision_only = {
        "scene_id": "v2x-radar-i",
        "frame_id": "000002",
        "fusion_status": "vision_only",
        "coordinate_frame": "camera_device",
        "x": None,
        "y": None,
        "z": None,
        "cluster_id": None,
        "association_anchor_kind": None,
        "association_anchor_uv": "[]",
    }
    pd.DataFrame([target, vision_only]).to_parquet(
        fusion / "tables/fused_targets.parquet", index=False
    )
    pd.DataFrame(
        [
            {
                "scene_id": "v2x-radar-i",
                "frame_id": "000001",
                "cluster_id": 0,
                "anchor_kind": "closest_point",
                "anchor_uv": "[10.0, 20.0]",
            }
        ]
    ).to_parquet(fusion / "tables/associations.parquet", index=False)
    return detection, fusion


def test_validate_v2x_outputs_accepts_complete_aligned_outputs(tmp_path):
    detection, fusion = _write_outputs(tmp_path)

    result = validate_v2x_outputs(detection, fusion, expected_frames=2)

    assert result["frames"] == 2
    assert result["fused_targets"] == 1
    assert result["status"] == "passed"


def test_validate_v2x_outputs_rejects_truth_leakage(tmp_path):
    detection, fusion = _write_outputs(tmp_path, forbidden_column=True)

    with pytest.raises(ValueError, match="ground_truth_det_id"):
        validate_v2x_outputs(detection, fusion, expected_frames=2)


def test_validate_v2x_outputs_rejects_corrupted_aggregate_counts(tmp_path):
    detection, fusion = _write_outputs(tmp_path)
    (fusion / "metrics.json").write_text(
        json.dumps({"aggregate": {"frames": 2, "fused_targets": 99}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fused_targets"):
        validate_v2x_outputs(detection, fusion, expected_frames=2)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("association_anchor_kind", None, "anchor kind"),
        ("association_anchor_kind", "nearest", "anchor kind"),
        ("association_anchor_uv", "[10.0, NaN]", "anchor UV"),
    ],
)
def test_validate_v2x_outputs_rejects_invalid_fused_anchor_contract(
    tmp_path, column, value, message
):
    detection, fusion = _write_outputs(tmp_path)
    path = fusion / "tables/fused_targets.parquet"
    targets = pd.read_parquet(path)
    targets.at[0, column] = value
    targets.to_parquet(path, index=False)

    with pytest.raises(ValueError, match=message):
        validate_v2x_outputs(detection, fusion, expected_frames=2)


def test_validate_v2x_outputs_rejects_anchor_mismatch_between_tables(tmp_path):
    detection, fusion = _write_outputs(tmp_path)
    path = fusion / "tables/associations.parquet"
    associations = pd.read_parquet(path)
    associations.at[0, "anchor_kind"] = "centroid"
    associations.to_parquet(path, index=False)

    with pytest.raises(ValueError, match="anchor metadata mismatch"):
        validate_v2x_outputs(detection, fusion, expected_frames=2)
