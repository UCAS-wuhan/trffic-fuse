from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from trafficfuse.detection.base import Detection, DetectorRuntime
from trafficfuse.v2x.detection import (
    V2XDetectionConfig,
    run_v2x_detection,
    v2x_camera_truth,
)
from trafficfuse.v2x.frames import iter_v2x_frames


def _write_fixture(root: Path) -> Path:
    training = root / "training"
    for name in ("image_1", "image_2", "image_3", "radar", "velodyne", "calib", "label_2"):
        (training / name).mkdir(parents=True)
    (root / "ImageSets").mkdir()
    (root / "ImageSets" / "val.txt").write_text("000001\n000002\n", encoding="utf-8")
    calibration = (
        "P2: 1000 0 768 0 0 1000 432 0 0 0 1 0\n"
        "R0_rect: 1 0 0 0 1 0 0 0 1\n"
        "Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "Tr_radar_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0\n"
    )
    labels = (
        "Car 0 0 0 10 20 30 40 1.5 1.8 4.2 0 1 10 0 42\n"
        "Truck 0 0 0 0 0 200 200 3 2.5 7 0 1 15 0 43\n"
        "Others 0 0 0 50 60 70 80 1 1 1 0 1 20 0 44\n"
    )
    for frame_id in ("000001", "000002"):
        for camera in ("image_1", "image_2", "image_3"):
            Image.new("RGB", (96, 64), "black").save(training / camera / f"{frame_id}.jpg")
        np.array([[3.0, 4.0, 0.0, 5.0, -2.0]], dtype="<f4").tofile(
            training / "radar" / f"{frame_id}.bin"
        )
        np.zeros((1, 4), dtype="<f4").tofile(training / "velodyne" / f"{frame_id}.bin")
        (training / "calib" / f"{frame_id}.txt").write_text(calibration, encoding="utf-8")
        (training / "label_2" / f"{frame_id}.txt").write_text(labels, encoding="utf-8")
    return root


class FakeDetector:
    runtime = DetectorRuntime("fake-coco", "abc123", "cpu", "fake", model_size=10)

    def predict(self, image_paths):
        return [
            [Detection(0, (10.0, 20.0, 30.0, 40.0), 2, "car", 0, "car", 0.9)] for _ in image_paths
        ]


def test_v2x_camera_truth_uses_only_visible_supported_boxes(tmp_path):
    frame = iter_v2x_frames(_write_fixture(tmp_path), split="val", max_frames=1)[0]

    truth = v2x_camera_truth(frame)

    assert [(item.det_id, item.class_name) for item in truth] == [(42, "car")]


def test_v2x_detection_writes_complete_cache_and_per_class_metrics(tmp_path):
    source = _write_fixture(tmp_path / "source")

    output = run_v2x_detection(
        source,
        tmp_path / "detections",
        FakeDetector(),
        V2XDetectionConfig(split="val", max_frames=2, visualization_count=1),
    )

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    frames = pd.read_parquet(output / "tables" / "detection_frames.parquet")
    assert metrics["dataset"] == "v2x-radar-i"
    assert metrics["split"] == "val"
    assert metrics["aggregate"]["detector_tp"] == 2
    assert metrics["per_class"]["car"]["detector_tp"] == 2
    assert frames["ignored_placeholder_truth"].tolist() == [1, 1]
    assert frames["ignored_unknown_truth"].tolist() == [1, 1]
    assert (output / "tables" / "vision_detections.parquet").is_file()
    assert len(list((output / "samples").glob("*.png"))) == 1
