from pathlib import Path

import pytest

from trafficfuse.cli import _load_experiment_config, build_parser, main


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


def test_fusion_cli_loads_extended_clustering_constraints_from_yaml(tmp_path, monkeypatch):
    config = tmp_path / "baseline.yaml"
    config.write_text(
        """dataset: v2x-radar-i
camera: image_2
split: val
clustering:
  eps_x_base: 0.04
  eps_y_base: 0.10
  eps_x_offset: 0.5
  eps_y_offset: 0.7
  max_z_difference_m: 0.8
  max_range_rate_difference_mps: 1.5
  min_neighbors: 1
association:
  algorithm: projected_anchor_hungarian
  box_expansion: 1.2
evaluation:
  cluster_point_set_iou_threshold: 0.5
""",
        encoding="utf-8",
    )
    captured = {}

    def fake_run(source, destination, run_config):
        captured["config"] = run_config
        return Path(destination)

    monkeypatch.setattr("trafficfuse.cli.run_v2x_fusion_baseline", fake_run)

    assert (
        main(
            [
                "fusion-baseline",
                "v2x-radar-i",
                "source",
                "out",
                "--config",
                str(config),
                "--detections",
                "detections",
            ]
        )
        == 0
    )
    clustering = captured["config"].clustering
    assert clustering.eps_x_offset == 0.5
    assert clustering.eps_y_offset == 0.7
    assert clustering.max_z_difference_m == 0.8
    assert clustering.max_range_rate_difference_mps == 1.5
    assert clustering.min_neighbors == 1
    assert captured["config"].clustering_algorithm == "range_adaptive_dbscan"
    assert captured["config"].association_algorithm == "projected_anchor_hungarian"


def test_experiment_config_rejects_unsupported_fusion_algorithm(tmp_path):
    config = tmp_path / "baseline.yaml"
    config.write_text(
        """dataset: v2x-radar-i
camera: image_2
clustering:
  algorithm: range_adaptive_dbscan
association:
  algorithm: projected_centroid_hungarian
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="association algorithm"):
        _load_experiment_config(config, "v2x-radar-i")


def test_view_3d_cli_dispatches_all_viewer_options():
    captured = {}

    def launcher(source, options):
        captured["source"] = source
        captured["options"] = options

    result = main(
        [
            "view-3d",
            "v2x-radar-i",
            "source",
            "--frame-id",
            "000080",
            "--point-size",
            "5",
            "--dynamic-threshold",
            "0.2",
            "--velocity-arrow-scale",
            "1.5",
        ],
        viewer_launcher=launcher,
    )

    assert result == 0
    assert captured["source"] == Path("source")
    assert captured["options"].frame_id == "000080"
    assert captured["options"].point_size == 5
    assert captured["options"].dynamic_threshold_mps == 0.2
    assert captured["options"].velocity_arrow_scale == 1.5


def test_view_3d_cli_uses_readable_radar_defaults():
    captured = {}

    main(
        ["view-3d", "v2x-radar-i", "source", "--frame-id", "000080"],
        viewer_launcher=lambda _source, options: captured.setdefault("options", options),
    )

    assert captured["options"].point_size == 0.7
    assert captured["options"].velocity_arrow_scale == 1.0


def test_view_3d_cli_requires_frame_and_rejects_retired_dataset():
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["view-3d", "v2x-radar-i", "source"])
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["view-3d", "infra-3drc", "source", "--frame-id", "000080"]
        )
