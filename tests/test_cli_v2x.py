from pathlib import Path

import pytest

from trafficfuse.cli import build_parser, main


def test_detection_cli_accepts_v2x_split_and_rejects_retired_dataset():
    parser = build_parser()

    args = parser.parse_args(
        [
            "detect",
            "v2x-radar-i",
            "source",
            "out",
            "--model",
            "models/yolov8l.pt",
            "--split",
            "val",
        ]
    )

    assert args.dataset == "v2x-radar-i"
    assert args.split == "val"
    with pytest.raises(SystemExit):
        parser.parse_args(["detect", "retired-dataset", "source", "out", "--model", "model.pt"])


def test_fusion_cli_requires_detection_cache_and_accepts_v2x_split():
    parser = build_parser()

    args = parser.parse_args(
        [
            "fusion-baseline",
            "v2x-radar-i",
            "source",
            "out",
            "--split",
            "val",
            "--detections",
            "cache",
        ]
    )

    assert args.dataset == "v2x-radar-i"
    assert args.split == "val"
    assert str(args.detections) == "cache"


def test_detection_cli_loads_experiment_values_from_yaml(tmp_path, monkeypatch):
    config = tmp_path / "baseline.yaml"
    config.write_text(
        """dataset: v2x-radar-i
camera: image_2
split: trainval
model:
  checkpoint: custom.pt
inference:
  image_size: 960
  confidence_threshold: 0.4
  nms_iou_threshold: 0.6
  device: cpu
  batch_size: 4
evaluation:
  box_iou_threshold: 0.55
""",
        encoding="utf-8",
    )
    captured = {}

    class FakeDetector:
        pass

    def factory(model_path, detector_config):
        captured["model"] = model_path
        captured["detector"] = detector_config
        return FakeDetector()

    def fake_run(source, destination, detector, run_config):
        captured["run"] = run_config
        return Path(destination)

    monkeypatch.setattr("trafficfuse.cli.run_v2x_detection", fake_run)

    assert (
        main(
            ["detect", "v2x-radar-i", "source", "out", "--config", str(config)],
            detector_factory=factory,
        )
        == 0
    )
    assert captured["model"] == Path("custom.pt")
    assert captured["detector"].image_size == 960
    assert captured["detector"].batch_size == 4
    assert captured["run"].split == "trainval"
    assert captured["run"].evaluation_iou_threshold == 0.55
