from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from trafficfuse.detection.base import Detection, DetectorRuntime
from trafficfuse.fusion.clustering import ClusteringConfig
from trafficfuse.v2x.detection import V2XDetectionConfig, run_v2x_detection
from trafficfuse.v2x.fusion import V2XFusionConfig, run_v2x_fusion_baseline
from trafficfuse.v2x.validation import validate_v2x_outputs


class FakeDetector:
    runtime = DetectorRuntime("fake-coco", "abc123", "cpu", "fake", model_size=10)

    def predict(self, image_paths):
        return [
            [Detection(0, (10.0, 20.0, 30.0, 40.0), 2, "car", 0, "car", 0.9)] for _ in image_paths
        ]


class EmptyDetector:
    runtime = DetectorRuntime("empty", "empty-sha", "cpu", "fake", model_size=1)

    def predict(self, image_paths):
        return [[] for _ in image_paths]


def _write_source(root: Path) -> Path:
    training = root / "training"
    for name in ("image_1", "image_2", "image_3", "radar", "velodyne", "calib", "label_2"):
        (training / name).mkdir(parents=True)
    (root / "ImageSets").mkdir()
    (root / "ImageSets" / "val.txt").write_text("000001\n000002\n", encoding="utf-8")
    calibration = (
        "P2: 100 0 20 0 0 100 20 0 0 0 1 0\n"
        "R0_rect: 1 0 0 0 1 0 0 0 1\n"
        "Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "Tr_radar_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0\n"
    )
    label = "Car 0 0 0 10 20 30 40 2 2 4 0 2 10 0 42\n"
    radar = np.array(
        [
            [0.0, 1.0, 10.0, np.sqrt(101.0), 1.0],
            [0.1, 1.0, 10.0, np.sqrt(101.01), 1.1],
            [0.2, 1.0, 10.0, np.sqrt(101.04), 0.9],
        ],
        dtype="<f4",
    )
    for frame_id in ("000001", "000002"):
        for camera in ("image_1", "image_2", "image_3"):
            Image.new("RGB", (100, 80), "white").save(training / camera / f"{frame_id}.jpg")
        radar.tofile(training / "radar" / f"{frame_id}.bin")
        np.zeros((1, 4), dtype="<f4").tofile(training / "velodyne" / f"{frame_id}.bin")
        (training / "calib" / f"{frame_id}.txt").write_text(calibration, encoding="utf-8")
        (training / "label_2" / f"{frame_id}.txt").write_text(label, encoding="utf-8")
    return root


def test_v2x_fusion_uses_raw_points_and_keeps_truth_out_of_deployment_rows(tmp_path):
    source = _write_source(tmp_path / "source")
    detection_cache = run_v2x_detection(
        source,
        tmp_path / "detections",
        FakeDetector(),
        V2XDetectionConfig(split="val", max_frames=1),
    )

    output = run_v2x_fusion_baseline(
        source,
        tmp_path / "fusion",
        V2XFusionConfig(
            split="val",
            max_frames=1,
            detections=detection_cache,
            clustering=ClusteringConfig(min_abs_range_rate_mps=0.1),
            visualization_count=1,
        ),
    )

    targets = pd.read_parquet(output / "tables" / "fused_targets.parquet")
    clusters = pd.read_parquet(output / "tables" / "radar_clusters.parquet")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert len(targets) == 1
    assert targets.iloc[0]["fusion_status"] == "fused"
    assert targets.iloc[0]["coordinate_frame"] == "camera_device"
    assert targets.iloc[0][["x", "y", "z"]].tolist() == pytest.approx([0.1, 10.0, -1.0])
    assert json.loads(clusters.iloc[0]["point_indices"]) == [0, 1, 2]
    forbidden = {"ground_truth_det_id", "radar_ground_truth_det_id", "vision_ground_truth_det_id"}
    assert not forbidden.intersection(targets.columns)
    assert metrics["aggregate"]["cluster_f1"] == 1.0
    assert metrics["aggregate"]["association_f1"] == 1.0
    assert (output / "samples" / "000001.png").is_file()


def test_v2x_fusion_rejects_incomplete_detection_cache(tmp_path):
    source = _write_source(tmp_path / "source")
    incomplete = run_v2x_detection(
        source,
        tmp_path / "detections",
        FakeDetector(),
        V2XDetectionConfig(split="val", max_frames=1),
    )

    with pytest.raises(ValueError, match="coverage mismatch"):
        run_v2x_fusion_baseline(
            source,
            tmp_path / "fusion",
            V2XFusionConfig(split="val", max_frames=2, detections=incomplete),
        )


def test_v2x_fusion_uses_closest_point_for_position_when_centroid_is_outside_box(tmp_path):
    source = _write_source(tmp_path / "source")
    radar = np.array(
        [
            [0.0, 1.0, 10.0, np.sqrt(101.0), 1.0],
            [5.0, 1.0, 10.0, np.sqrt(126.0), 1.0],
            [5.0, 1.0, 10.1, np.sqrt(128.01), 1.0],
        ],
        dtype="<f4",
    )
    radar.tofile(source / "training/radar/000001.bin")
    detection_cache = run_v2x_detection(
        source,
        tmp_path / "detections",
        FakeDetector(),
        V2XDetectionConfig(split="val", max_frames=1),
    )

    output = run_v2x_fusion_baseline(
        source,
        tmp_path / "fusion",
        V2XFusionConfig(
            split="val",
            max_frames=1,
            detections=detection_cache,
            clustering=ClusteringConfig(
                eps_x_base=0.0,
                eps_y_base=0.0,
                eps_x_offset=10.0,
                eps_y_offset=10.0,
                min_neighbors=1,
            ),
        ),
    )

    target = pd.read_parquet(output / "tables/fused_targets.parquet").iloc[0]
    association = pd.read_parquet(output / "tables/associations.parquet").iloc[0]
    assert target["association_anchor_kind"] == "closest_point"
    assert association["anchor_kind"] == "closest_point"
    assert target[["x", "y", "z"]].tolist() == pytest.approx([0.0, 10.0, -1.0])


def test_v2x_fusion_preserves_complete_schemas_when_every_result_is_empty(tmp_path):
    source = _write_source(tmp_path / "source")
    detection_cache = run_v2x_detection(
        source,
        tmp_path / "detections",
        EmptyDetector(),
        V2XDetectionConfig(split="val", max_frames=1),
    )
    output = run_v2x_fusion_baseline(
        source,
        tmp_path / "fusion",
        V2XFusionConfig(
            split="val",
            max_frames=1,
            detections=detection_cache,
            clustering=ClusteringConfig(min_abs_range_rate_mps=10.0),
        ),
    )

    expected = {
        "radar_clusters.parquet": {"cluster_id", "centroid_xyz", "mean_radial_velocity"},
        "radar_noise.parquet": {"point_index"},
        "association_candidates.parquet": {"cluster_id", "box_index", "cost"},
        "associations.parquet": {"cluster_id", "box_index", "is_correct"},
        "fused_targets.parquet": {"object_id", "fusion_status", "x", "model_sha256"},
    }
    for name, required_columns in expected.items():
        table = pd.read_parquet(output / "tables" / name)
        assert table.empty
        assert required_columns <= set(table.columns)
    assert validate_v2x_outputs(detection_cache, output, expected_frames=1)["targets"] == 0
