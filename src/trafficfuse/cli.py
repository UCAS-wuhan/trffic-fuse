"""TrafficFuse dataset normalization CLI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import yaml

from trafficfuse.adapters import get_adapter
from trafficfuse.adapters.base import ConversionOptions
from trafficfuse.detection.base import DetectorConfig, VisionDetector
from trafficfuse.export import export_company_targets
from trafficfuse.fusion.clustering import ClusteringConfig
from trafficfuse.v2x.detection import V2XDetectionConfig, run_v2x_detection
from trafficfuse.v2x.fusion import (
    ASSOCIATION_ALGORITHM,
    CLUSTERING_ALGORITHM,
    V2XFusionConfig,
    run_v2x_fusion_baseline,
)

if TYPE_CHECKING:
    from trafficfuse.v2x.viewer_open3d import ViewerOptions

DEFAULT_EXPERIMENT_CONFIG = Path("configs/v2x-radar-i-baseline.yaml")


def _load_experiment_config(path: Path, dataset: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"experiment config not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("experiment config must contain a YAML mapping")
    if payload.get("dataset") != dataset:
        raise ValueError(f"experiment config dataset must be {dataset}")
    if payload.get("camera") != "image_2":
        raise ValueError("V2X fusion baseline requires camera image_2")
    clustering_algorithm = payload.get("clustering", {}).get("algorithm")
    if clustering_algorithm not in {None, "range_adaptive_dbscan"}:
        raise ValueError("clustering algorithm must be range_adaptive_dbscan")
    association_algorithm = payload.get("association", {}).get("algorithm")
    if association_algorithm not in {None, ASSOCIATION_ALGORITHM}:
        raise ValueError(f"association algorithm must be {ASSOCIATION_ALGORITHM}")
    return payload


def _configured(cli_value, config: dict, section: str | None, name: str, default):
    if cli_value is not None:
        return cli_value
    values = config if section is None else config.get(section, {})
    return values.get(name, default)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trafficfuse")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="inspect a source dataset without changing it")
    inspect.add_argument("dataset")
    inspect.add_argument("source", type=Path)
    inspect.add_argument("--save", type=Path)
    convert = commands.add_parser("convert", help="normalize a source dataset")
    convert.add_argument("dataset")
    convert.add_argument("source", type=Path)
    convert.add_argument("destination", type=Path)
    convert.add_argument("--sync-tolerance-ms", type=float, default=50.0)
    convert.add_argument("--dry-run", action="store_true")
    validate = commands.add_parser("validate", help="display a normalized validation report")
    validate.add_argument("dataset_dir", type=Path)
    export = commands.add_parser("export-targets", help="export target-level company JSONL")
    export.add_argument("targets_parquet", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument("--allow-source-coordinates", action="store_true")
    fusion = commands.add_parser("fusion-baseline", help="run a target-level fusion baseline")
    fusion.add_argument("dataset", choices=["v2x-radar-i"])
    fusion.add_argument("source", type=Path)
    fusion.add_argument("destination", type=Path)
    fusion.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENT_CONFIG)
    fusion.add_argument("--split", choices=["train", "val", "trainval", "test"])
    fusion.add_argument("--max-frames", type=int)
    fusion.add_argument("--eps-x", type=float)
    fusion.add_argument("--eps-y", type=float)
    fusion.add_argument("--eps-x-offset", type=float)
    fusion.add_argument("--eps-y-offset", type=float)
    fusion.add_argument("--max-z-difference", type=float)
    fusion.add_argument("--max-range-rate-difference", type=float)
    fusion.add_argument("--min-neighbors", type=int)
    fusion.add_argument("--max-range", type=float)
    fusion.add_argument("--min-abs-range-rate", type=float)
    fusion.add_argument("--box-expansion", type=float)
    fusion.add_argument("--cluster-iou", type=float)
    fusion.add_argument("--visualizations", type=int)
    fusion.add_argument("--detections", type=Path, required=True)
    detect = commands.add_parser("detect", help="run and cache visual detections")
    detect.add_argument("dataset", choices=["v2x-radar-i"])
    detect.add_argument("source", type=Path)
    detect.add_argument("destination", type=Path)
    detect.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENT_CONFIG)
    detect.add_argument("--model", type=Path)
    detect.add_argument("--split", choices=["train", "val", "trainval", "test"])
    detect.add_argument("--max-frames", type=int)
    detect.add_argument("--image-size", type=int)
    detect.add_argument("--confidence", type=float)
    detect.add_argument("--nms-iou", type=float)
    detect.add_argument("--device")
    detect.add_argument("--batch-size", type=int)
    detect.add_argument("--evaluation-iou", type=float)
    detect.add_argument("--visualizations", type=int)
    viewer = commands.add_parser("view-3d", help="交互查看 V2X 雷达、LiDAR 和三维真值框")
    viewer.add_argument("dataset", choices=["v2x-radar-i"])
    viewer.add_argument("source", type=Path)
    viewer.add_argument("--frame-id", required=True)
    viewer.add_argument("--point-size", type=float, default=0.7)
    viewer.add_argument("--dynamic-threshold", type=float, default=0.1)
    viewer.add_argument("--velocity-arrow-scale", type=float, default=1.0)
    return parser


def main(
    argv: list[str] | None = None,
    *,
    detector_factory: Callable[[Path, DetectorConfig], VisionDetector] | None = None,
    viewer_launcher: Callable[[Path, ViewerOptions], None] | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "view-3d":
        from trafficfuse.v2x.viewer_open3d import (
            ViewerOptions,
            launch_v2x_open3d_viewer,
        )

        options = ViewerOptions(
            frame_id=args.frame_id,
            point_size=args.point_size,
            dynamic_threshold_mps=args.dynamic_threshold,
            velocity_arrow_scale=args.velocity_arrow_scale,
        )
        launcher = viewer_launcher or launch_v2x_open3d_viewer
        launcher(args.source, options)
        return 0
    if args.command == "inspect":
        result = asdict(get_adapter(args.dataset).inspect(args.source))
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    if args.command == "convert":
        options = ConversionOptions(
            sync_tolerance_ns=int(args.sync_tolerance_ms * 1_000_000), dry_run=args.dry_run
        )
        get_adapter(args.dataset).convert(args.source, args.destination, options)
        print(json.dumps({"destination": str(args.destination), "dry_run": args.dry_run}))
        return 0
    if args.command == "validate":
        report = args.dataset_dir / "validation_report.json"
        if not report.is_file():
            raise FileNotFoundError(f"validation report not found: {report}")
        print(report.read_text(encoding="utf-8"), end="")
        return 0
    if args.command == "detect":
        experiment = _load_experiment_config(args.config, args.dataset)
        model_value = args.model or experiment.get("model", {}).get("checkpoint")
        if not model_value:
            raise ValueError("detector checkpoint is missing from CLI and experiment config")
        model = Path(model_value)
        batch_size = _configured(args.batch_size, experiment, "inference", "batch_size", 16)
        detector_config = DetectorConfig(
            image_size=_configured(args.image_size, experiment, "inference", "image_size", 640),
            confidence_threshold=_configured(
                args.confidence, experiment, "inference", "confidence_threshold", 0.25
            ),
            nms_iou_threshold=_configured(
                args.nms_iou, experiment, "inference", "nms_iou_threshold", 0.7
            ),
            device=_configured(args.device, experiment, "inference", "device", "0"),
            batch_size=batch_size,
        )
        if detector_factory is None:
            from trafficfuse.detection.ultralytics_backend import UltralyticsDetector

            detector_factory = UltralyticsDetector
        detector = detector_factory(model, detector_config)
        run_config = V2XDetectionConfig(
            split=_configured(args.split, experiment, None, "split", "val"),
            max_frames=args.max_frames,
            batch_size=batch_size,
            evaluation_iou_threshold=_configured(
                args.evaluation_iou, experiment, "evaluation", "box_iou_threshold", 0.5
            ),
            visualization_count=_configured(
                args.visualizations, experiment, "output", "visualizations", 0
            ),
        )
        run_v2x_detection(args.source, args.destination, detector, run_config)
        print(
            json.dumps(
                {
                    "destination": str(args.destination),
                    "vision_source": "coco-yolov8",
                    "model": str(model),
                }
            )
        )
        return 0
    if args.command == "fusion-baseline":
        experiment = _load_experiment_config(args.config, args.dataset)
        config = V2XFusionConfig(
            split=_configured(args.split, experiment, None, "split", "val"),
            clustering=ClusteringConfig(
                eps_x_base=_configured(
                    args.eps_x, experiment, "clustering", "eps_x_base", 0.1
                ),
                eps_y_base=_configured(
                    args.eps_y, experiment, "clustering", "eps_y_base", 0.25
                ),
                eps_x_offset=_configured(
                    args.eps_x_offset, experiment, "clustering", "eps_x_offset", 1.5
                ),
                eps_y_offset=_configured(
                    args.eps_y_offset, experiment, "clustering", "eps_y_offset", 1.5
                ),
                max_z_difference_m=_configured(
                    args.max_z_difference,
                    experiment,
                    "clustering",
                    "max_z_difference_m",
                    None,
                ),
                max_range_rate_difference_mps=_configured(
                    args.max_range_rate_difference,
                    experiment,
                    "clustering",
                    "max_range_rate_difference_mps",
                    None,
                ),
                min_neighbors=_configured(
                    args.min_neighbors, experiment, "clustering", "min_neighbors", 2
                ),
                max_range_m=_configured(
                    args.max_range, experiment, "clustering", "max_range_m", 100.0
                ),
                min_abs_range_rate_mps=_configured(
                    args.min_abs_range_rate,
                    experiment,
                    "clustering",
                    "min_abs_range_rate_mps",
                    0.1,
                ),
            ),
            box_expansion=_configured(
                args.box_expansion, experiment, "association", "box_expansion", 1.2
            ),
            cluster_iou_threshold=_configured(
                args.cluster_iou,
                experiment,
                "evaluation",
                "cluster_point_set_iou_threshold",
                0.5,
            ),
            max_frames=args.max_frames,
            detections=args.detections,
            visualization_count=_configured(
                args.visualizations, experiment, "output", "visualizations", 0
            ),
            clustering_algorithm=_configured(
                None,
                experiment,
                "clustering",
                "algorithm",
                CLUSTERING_ALGORITHM,
            ),
            association_algorithm=_configured(
                None,
                experiment,
                "association",
                "algorithm",
                ASSOCIATION_ALGORITHM,
            ),
        )
        run_v2x_fusion_baseline(args.source, args.destination, config)
        print(json.dumps({"destination": str(args.destination), "vision_source": "detections"}))
        return 0
    rows = pd.read_parquet(args.targets_parquet).to_dict(orient="records")
    frame_table = args.targets_parquet.parent / "frame_metrics.parquet"
    frames = None
    if frame_table.is_file():
        frames = pd.read_parquet(frame_table).to_dict(orient="records")
    count = export_company_targets(
        args.destination,
        rows,
        frames=frames,
        allow_source_coordinates=args.allow_source_coordinates,
    )
    print(json.dumps({"frames": count, "destination": str(args.destination)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
