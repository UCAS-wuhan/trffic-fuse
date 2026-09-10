import json

import numpy as np
import pandas as pd
import pytest

from trafficfuse.algorithms import FrameBundle
from trafficfuse.cli import main
from trafficfuse.export import export_company_targets


def test_cli_inspect_emits_json(tmp_path, capsys):
    (tmp_path / "training" / "radar").mkdir(parents=True)
    assert main(["inspect", "v2x-radar-i", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["dataset"] == "v2x-radar-i"


def test_frame_bundle_rejects_unready_inputs_by_default():
    with pytest.raises(ValueError, match="synchronized"):
        FrameBundle("s", "cam", "f", 1, sync_status="out_of_tolerance")


def test_company_export_blocks_non_device_coordinates(tmp_path):
    target = {
        "device_id": "cam",
        "timestamp_ns": 1,
        "track_id": "7",
        "class_name": "car",
        "coordinate_frame": "source_local_enu",
        "x": 1.0,
        "y": 2.0,
        "z": 0.0,
    }
    with pytest.raises(ValueError, match="camera_device"):
        export_company_targets(tmp_path / "blocked.jsonl", [target])
    export_company_targets(tmp_path / "research.jsonl", [target], allow_source_coordinates=True)
    payload = json.loads((tmp_path / "research.jsonl").read_text())
    assert payload["non_production"] is True


def test_company_export_groups_v2x_targets_by_frame_and_preserves_contract(tmp_path):
    targets = pd.DataFrame(
        [
            {
                "scene_id": "v2x-radar-i",
                "frame_id": frame_id,
                "device_id": "image_2",
                "object_id": f"{frame_id}:prediction:0",
                "track_id": None,
                "class_id": 0,
                "class_name": "car",
                "bbox_xyxy": "[1.0, 2.0, 3.0, 4.0]",
                "detector_confidence": 0.9,
                "association_anchor_kind": (
                    "centroid" if frame_id == "000001" else None
                ),
                "association_anchor_uv": (
                    "[20.0, 30.0]" if frame_id == "000001" else "[]"
                ),
                "coordinate_frame": "camera_device",
                "x": 1.0 if frame_id == "000001" else np.nan,
                "y": 20.0 if frame_id == "000001" else np.nan,
                "z": 0.5 if frame_id == "000001" else np.nan,
                "radial_velocity": 2.0 if frame_id == "000001" else np.nan,
                "cluster_id": 3 if frame_id == "000001" else np.nan,
                "point_indices": "[4, 8]" if frame_id == "000001" else "[]",
                "model_name": "yolov8l.pt",
                "model_sha256": "abc",
                "fusion_status": "fused" if frame_id == "000001" else "vision_only",
                "source": "v2x_zero_shot_target_fusion",
                "quality_flags": "[]" if frame_id == "000001" else '["unassociated_radar"]',
            }
            for frame_id in ("000001", "000002")
        ]
    )

    frames = [
        {"scene_id": "v2x-radar-i", "frame_id": frame_id, "device_id": "image_2"}
        for frame_id in ("000001", "000002", "000003")
    ]
    count = export_company_targets(
        tmp_path / "targets.jsonl", targets.to_dict("records"), frames=frames
    )
    payloads = [json.loads(line) for line in (tmp_path / "targets.jsonl").read_text().splitlines()]

    assert count == 3
    assert [payload["frame_id"] for payload in payloads] == ["000001", "000002", "000003"]
    first = payloads[0]["targets"][0]
    assert first["object_id"] == "000001:prediction:0"
    assert first["bbox_xyxy"] == [1.0, 2.0, 3.0, 4.0]
    assert first["point_indices"] == [4, 8]
    assert first["cluster_id"] == 3
    assert first["association_anchor_kind"] == "centroid"
    assert first["association_anchor_uv"] == [20.0, 30.0]
    second = payloads[1]["targets"][0]
    assert second["position"] == {"x": None, "y": None, "z": None}
    assert second["quality_flags"] == ["unassociated_radar"]
    assert payloads[2]["targets"] == []
