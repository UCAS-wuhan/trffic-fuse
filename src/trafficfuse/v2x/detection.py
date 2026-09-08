"""Run, evaluate, and cache image_2 detections for V2X-Radar-I."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw

from trafficfuse.detection.base import Detection, VisionDetector
from trafficfuse.detection.cache import (
    DETECTION_COLUMNS,
    FRAME_COLUMNS,
    MATCH_COLUMNS,
    load_detection_cache,
)
from trafficfuse.detection.evaluation import CameraTruth, evaluate_detections
from trafficfuse.reporting import ValidationReport
from trafficfuse.storage import CanonicalDatasetWriter, write_records_parquet
from trafficfuse.v2x.frames import V2XFrame, iter_v2x_frames


@dataclass(frozen=True, slots=True)
class V2XDetectionConfig:
    split: str = "val"
    max_frames: int | None = None
    batch_size: int = 16
    evaluation_iou_threshold: float = 0.5
    visualization_count: int = 0

    def __post_init__(self) -> None:
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not 0 <= self.evaluation_iou_threshold <= 1:
            raise ValueError("evaluation_iou_threshold must be between zero and one")
        if self.visualization_count < 0:
            raise ValueError("visualization_count cannot be negative")


def v2x_camera_truth(frame: V2XFrame) -> list[CameraTruth]:
    return [
        CameraTruth(
            det_id=label.target_id,
            bbox_xyxy=label.bbox_xyxy,
            source_category_id=label.class_id,
            class_id=label.class_id,
            class_name=label.class_name,
        )
        for label in frame.labels
        if label.is_visible_2d and label.class_id is not None
    ]


def _scores(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    tp = sum(int(row["detector_tp"]) for row in rows)
    fp = sum(int(row["detector_fp"]) for row in rows)
    fn = sum(int(row["detector_fn"]) for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "detector_tp": tp,
        "detector_fp": fp,
        "detector_fn": fn,
        "detector_precision": precision,
        "detector_recall": recall,
        "detector_f1": f1,
        "detector_mean_matched_iou": (
            sum(float(row["detector_mean_matched_iou"]) * int(row["detector_tp"]) for row in rows)
            / tp
            if tp
            else 0.0
        ),
        "frames": len(rows),
        "detections": sum(int(row["detection_count"]) for row in rows),
        "supported_truth": sum(int(row["supported_truth"]) for row in rows),
        "ignored_placeholder_truth": sum(
            int(row.get("ignored_placeholder_truth", 0)) for row in rows
        ),
        "ignored_unknown_truth": sum(int(row.get("ignored_unknown_truth", 0)) for row in rows),
    }


def _write_table(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    if rows:
        write_records_parquet(path, rows)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=columns).to_parquet(path, index=False)


def _render(frame: V2XFrame, detections: list[Detection], destination: Path) -> None:
    image = Image.open(frame.camera_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for detection in detections:
        draw.rectangle(detection.bbox_xyxy, outline="#00b050", width=3)
        draw.text(
            (detection.bbox_xyxy[0], max(0, detection.bbox_xyxy[1] - 14)),
            f"{detection.class_name} {detection.confidence:.2f}",
            fill="#00b050",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def run_v2x_detection(
    source: Path | str,
    destination: Path | str,
    detector: VisionDetector,
    config: V2XDetectionConfig,
) -> Path:
    source_path = Path(source).resolve()
    frames = iter_v2x_frames(source_path, config.split, config.max_frames)
    if not frames:
        raise ValueError("no V2X-Radar-I frames selected")
    detection_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    per_class_rows: dict[str, list[dict[str, Any]]] = {}
    samples: list[tuple[V2XFrame, list[Detection]]] = []
    for offset in range(0, len(frames), config.batch_size):
        batch = frames[offset : offset + config.batch_size]
        predictions = detector.predict([frame.camera_path for frame in batch])
        if len(predictions) != len(batch):
            raise ValueError("detector result count does not match V2X frame batch")
        for frame, detections in zip(batch, predictions, strict=True):
            indices = [item.detection_index for item in detections]
            if indices != list(range(len(detections))):
                raise ValueError(f"non-contiguous detection indices in frame {frame.frame_id}")
            truth = v2x_camera_truth(frame)
            evaluation = evaluate_detections(detections, truth, config.evaluation_iou_threshold)
            common = {
                "scene_id": frame.scene_id,
                "frame_id": frame.frame_id,
                "camera_timestamp_ns": None,
            }
            for detection in detections:
                detection_rows.append(
                    {
                        **common,
                        **asdict(detection),
                        "model_name": detector.runtime.model_name,
                        "model_sha256": detector.runtime.model_sha256,
                    }
                )
            for match in evaluation.matches:
                match_rows.append(
                    {
                        "scene_id": frame.scene_id,
                        "frame_id": frame.frame_id,
                        "detection_index": match.detection_index,
                        "ground_truth_det_id": match.det_id,
                        "iou": match.iou,
                    }
                )
            ignored_placeholder = sum(not label.is_visible_2d for label in frame.labels)
            ignored_unknown = sum(
                label.is_visible_2d and label.class_id is None for label in frame.labels
            )
            frame_rows.append(
                {
                    **common,
                    "image_path": str(frame.camera_path),
                    "detection_count": len(detections),
                    "detector_tp": evaluation.true_positive,
                    "detector_fp": evaluation.false_positive,
                    "detector_fn": evaluation.false_negative,
                    "detector_mean_matched_iou": evaluation.mean_matched_iou,
                    "supported_truth": evaluation.supported_truth_count,
                    "unsupported_truth": evaluation.unsupported_truth,
                    "ignored_placeholder_truth": ignored_placeholder,
                    "ignored_unknown_truth": ignored_unknown,
                }
            )
            class_names = {item.class_name for item in detections} | {
                item.class_name for item in truth
            }
            for class_name in class_names:
                class_detections = [item for item in detections if item.class_name == class_name]
                class_truth = [item for item in truth if item.class_name == class_name]
                class_evaluation = evaluate_detections(
                    class_detections, class_truth, config.evaluation_iou_threshold
                )
                per_class_rows.setdefault(class_name, []).append(
                    {
                        "detector_tp": class_evaluation.true_positive,
                        "detector_fp": class_evaluation.false_positive,
                        "detector_fn": class_evaluation.false_negative,
                        "detector_mean_matched_iou": class_evaluation.mean_matched_iou,
                        "detection_count": len(class_detections),
                        "supported_truth": len(class_truth),
                    }
                )
            if len(samples) < config.visualization_count:
                samples.append((frame, list(detections)))
    aggregate = _scores(frame_rows)
    aggregate["filtered_detector_classes"] = int(
        getattr(detector, "filtered_detector_classes", 0)
    )
    metrics = {
        "dataset": "v2x-radar-i",
        "split": config.split,
        "vision_source": "coco-yolov8",
        "aggregate": aggregate,
        "per_class": {name: _scores(rows) for name, rows in sorted(per_class_rows.items())},
        "config": asdict(config),
        "runtime": asdict(detector.runtime),
    }
    report = ValidationReport("v2x-radar-i-vision-detections")
    for name, value in aggregate.items():
        if isinstance(value, int):
            report.set_count(name, value)
        else:
            report.set_metric(name, value)
    report.warning(
        "zero_shot_detector",
        "COCO YOLOv8l is not fine-tuned on V2X-Radar-I; metrics are a pipeline baseline",
    )
    destination_path = Path(destination).resolve()
    with CanonicalDatasetWriter(destination_path) as writer:
        writer.write_yaml(
            "dataset.yaml",
            {
                "name": "v2x-radar-i-vision-detections",
                "source": str(source_path),
                "split": config.split,
                "camera": "image_2",
                "runtime": asdict(detector.runtime),
                "config": asdict(config),
            },
        )
        _write_table(
            writer.path("tables/vision_detections.parquet"),
            detection_rows,
            DETECTION_COLUMNS,
        )
        _write_table(writer.path("tables/detection_frames.parquet"), frame_rows, FRAME_COLUMNS)
        _write_table(writer.path("tables/detection_matches.parquet"), match_rows, MATCH_COLUMNS)
        writer.write_json("metrics.json", metrics)
        for frame, detections in samples:
            _render(frame, detections, writer.path(f"samples/{frame.frame_id}.png"))
        report.write(writer.staging)
    load_detection_cache(destination_path, frames)
    return destination_path
