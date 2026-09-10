"""V2X-Radar-I radar clustering and target-level camera association."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trafficfuse.detection.base import Detection
from trafficfuse.detection.cache import (
    load_detection_cache,
    load_detection_frame_rows,
    load_detection_matches,
    load_detection_metadata,
)
from trafficfuse.fusion.association import (
    VisionBox,
    associate_clusters_to_boxes,
    association_anchor_xyz,
)
from trafficfuse.fusion.clustering import ClusteringConfig, range_adaptive_dbscan
from trafficfuse.fusion.evaluation import evaluate_associations, evaluate_clusters
from trafficfuse.fusion.visualization import render_fusion_frame
from trafficfuse.reporting import ValidationReport
from trafficfuse.storage import CanonicalDatasetWriter, write_records_parquet
from trafficfuse.v2x.detection import v2x_camera_truth
from trafficfuse.v2x.frames import iter_v2x_frames
from trafficfuse.v2x.geometry import camera_to_device, derive_radar_truth, transform_points
from trafficfuse.v2x.radar import read_v2x_radar

ASSOCIATION_ALGORITHM = "projected_anchor_hungarian"
CLUSTERING_ALGORITHM = "range_adaptive_dbscan"

COMMON_COLUMNS = [
    "scene_id",
    "frame_id",
    "camera_timestamp_ns",
    "radar_timestamp_ns",
]
RADAR_CLUSTER_COLUMNS = COMMON_COLUMNS + [
    "cluster_id",
    "point_indices",
    "centroid_xyz",
    "closest_point_xyz",
    "min_xyz",
    "max_xyz",
    "mean_radial_velocity",
    "mean_rcs",
]
RADAR_NOISE_COLUMNS = COMMON_COLUMNS + ["point_index"]
ASSOCIATION_CANDIDATE_COLUMNS = COMMON_COLUMNS + [
    "cluster_id",
    "box_index",
    "det_id",
    "cost",
    "centroid_uv",
    "closest_uv",
]
ASSOCIATION_COLUMNS = COMMON_COLUMNS + [
    "cluster_id",
    "box_index",
    "det_id",
    "cost",
    "anchor_kind",
    "anchor_uv",
    "radar_ground_truth_det_id",
    "vision_ground_truth_det_id",
    "is_correct",
]
FUSED_TARGET_COLUMNS = COMMON_COLUMNS + [
    "device_id",
    "object_id",
    "track_id",
    "class_id",
    "class_name",
    "source",
    "coordinate_frame",
    "x",
    "y",
    "z",
    "radial_velocity",
    "cluster_id",
    "point_indices",
    "bbox_xyxy",
    "detector_class_id",
    "detector_class_name",
    "detector_confidence",
    "association_anchor_kind",
    "association_anchor_uv",
    "model_name",
    "model_sha256",
    "fusion_status",
    "quality_flags",
]
FRAME_METRIC_COLUMNS = COMMON_COLUMNS + [
    "detection_count",
    "detector_tp",
    "detector_fp",
    "detector_fn",
    "cluster_tp",
    "cluster_fp",
    "cluster_fn",
    "cluster_mean_best_iou",
    "association_tp",
    "association_fp",
    "association_fn",
    "input_points",
    "accepted_dynamic_points",
    "rejected_points",
    "clusters",
    "fused_targets",
    "vision_only_targets",
    "radar_only_clusters",
    "truth_targets_without_radar",
]


@dataclass(frozen=True, slots=True)
class V2XFusionConfig:
    split: str = "val"
    clustering: ClusteringConfig = ClusteringConfig()
    box_expansion: float = 1.2
    cluster_iou_threshold: float = 0.5
    max_frames: int | None = None
    detections: Path | None = None
    visualization_count: int = 0
    clustering_algorithm: str = CLUSTERING_ALGORITHM
    association_algorithm: str = ASSOCIATION_ALGORITHM

    def __post_init__(self) -> None:
        if self.detections is None:
            raise ValueError("V2X fusion requires a detections cache")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be positive")
        if self.box_expansion < 1:
            raise ValueError("box_expansion must be at least one")
        if not 0 <= self.cluster_iou_threshold <= 1:
            raise ValueError("cluster_iou_threshold must be between zero and one")
        if self.visualization_count < 0:
            raise ValueError("visualization_count cannot be negative")
        if self.clustering_algorithm != CLUSTERING_ALGORITHM:
            raise ValueError(
                f"clustering algorithm must be {CLUSTERING_ALGORITHM}, "
                f"got {self.clustering_algorithm}"
            )
        if self.association_algorithm != ASSOCIATION_ALGORITHM:
            raise ValueError(
                f"association algorithm must be {ASSOCIATION_ALGORITHM}, "
                f"got {self.association_algorithm}"
            )


def _vision_boxes(detections: tuple[Detection, ...]) -> list[VisionBox]:
    return [
        VisionBox(
            box_index=item.detection_index,
            det_id=None,
            bbox_xyxy=item.bbox_xyxy,
            source_class_id=item.detector_class_id,
            class_name=item.class_name,
            track_id=None,
            confidence=item.confidence,
            class_id=item.class_id,
            detector_class_id=item.detector_class_id,
            detector_class_name=item.detector_class_name,
        )
        for item in detections
    ]


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    result: dict[str, float | int] = {"frames": len(rows)}
    for prefix in ("detector", "cluster", "association"):
        tp = sum(int(row[f"{prefix}_tp"]) for row in rows)
        fp = sum(int(row[f"{prefix}_fp"]) for row in rows)
        fn = sum(int(row[f"{prefix}_fn"]) for row in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        result.update(
            {
                f"{prefix}_tp": tp,
                f"{prefix}_fp": fp,
                f"{prefix}_fn": fn,
                f"{prefix}_precision": precision,
                f"{prefix}_recall": recall,
                f"{prefix}_f1": (
                    2 * precision * recall / (precision + recall) if precision + recall else 0.0
                ),
            }
        )
    cluster_count = sum(int(row["clusters"]) for row in rows)
    result.update(
        {
            "clusters": cluster_count,
            "cluster_mean_best_iou": (
                sum(float(row["cluster_mean_best_iou"]) * int(row["clusters"]) for row in rows)
                / cluster_count
                if cluster_count
                else 0.0
            ),
            "detections": sum(int(row["detection_count"]) for row in rows),
            "fused_targets": sum(int(row["fused_targets"]) for row in rows),
            "vision_only_targets": sum(int(row["vision_only_targets"]) for row in rows),
            "radar_only_clusters": sum(int(row["radar_only_clusters"]) for row in rows),
            "truth_targets_without_radar": sum(
                int(row["truth_targets_without_radar"]) for row in rows
            ),
        }
    )
    return result


def _write_table(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    if rows:
        write_records_parquet(path, rows)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=columns).to_parquet(path, index=False)


def run_v2x_fusion_baseline(
    source: Path | str, destination: Path | str, config: V2XFusionConfig
) -> Path:
    source_path = Path(source).resolve()
    frames = iter_v2x_frames(source_path, config.split, config.max_frames)
    if not frames:
        raise ValueError("no V2X-Radar-I frames selected")
    cached = load_detection_cache(config.detections, frames)
    cached_matches = load_detection_matches(config.detections)
    cached_frame_rows = load_detection_frame_rows(config.detections, frames)
    detector_runtime = load_detection_metadata(config.detections)["runtime"]
    cluster_rows: list[dict[str, Any]] = []
    noise_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    association_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    visualization_items = []
    for frame in frames:
        key = (frame.scene_id, frame.frame_id)
        points = read_v2x_radar(frame.radar_path)
        clustering = range_adaptive_dbscan(points, config.clustering)
        radar_truth = derive_radar_truth(points, frame.labels, frame.calibration)
        boxes = _vision_boxes(cached[key])
        associations = associate_clusters_to_boxes(
            clustering.clusters,
            boxes,
            frame.calibration.radar_to_camera,
            frame.calibration.projection,
            config.box_expansion,
        )
        cluster_metrics = evaluate_clusters(
            clustering.clusters, radar_truth, config.cluster_iou_threshold
        )
        evaluation_ids = {
            box.box_index: cached_matches[(frame.scene_id, frame.frame_id, box.box_index)]
            for box in boxes
            if (frame.scene_id, frame.frame_id, box.box_index) in cached_matches
        }
        radar_truth_ids = {item.det_id for item in radar_truth}
        camera_truth_ids = {item.det_id for item in v2x_camera_truth(frame)}
        association_metrics = evaluate_associations(
            associations.assignments,
            cluster_metrics.matches,
            radar_truth_ids & camera_truth_ids,
            evaluation_ids,
        )
        truth_by_cluster = {item.cluster_id: item.det_id for item in cluster_metrics.matches}
        clusters_by_id = {item.cluster_id: item for item in clustering.clusters}
        assignments_by_box = {item.box_index: item for item in associations.assignments}
        common = {
            "scene_id": frame.scene_id,
            "frame_id": frame.frame_id,
            "camera_timestamp_ns": None,
            "radar_timestamp_ns": None,
        }
        for cluster in clustering.clusters:
            cluster_rows.append({**common, **asdict(cluster)})
        for point_index in clustering.noise_point_indices:
            noise_rows.append({**common, "point_index": point_index})
        for candidate in associations.candidates:
            candidate_rows.append({**common, **asdict(candidate)})
        for assignment in associations.assignments:
            vision_truth_id = evaluation_ids.get(assignment.box_index)
            radar_truth_id = truth_by_cluster.get(assignment.cluster_id)
            association_rows.append(
                {
                    **common,
                    **asdict(assignment),
                    "radar_ground_truth_det_id": radar_truth_id,
                    "vision_ground_truth_det_id": vision_truth_id,
                    "is_correct": radar_truth_id is not None and radar_truth_id == vision_truth_id,
                }
            )
        for box in boxes:
            assignment = assignments_by_box.get(box.box_index)
            cluster = clusters_by_id.get(assignment.cluster_id) if assignment else None
            if cluster is None:
                device_position = (None, None, None)
            else:
                radar_position = association_anchor_xyz(cluster, assignment)
                camera_position = transform_points(
                    np.asarray([radar_position]), frame.calibration.radar_to_camera
                )
                device_position = tuple(camera_to_device(camera_position)[0])
            target_rows.append(
                {
                    **common,
                    "device_id": "image_2",
                    "object_id": f"{frame.frame_id}:prediction:{box.box_index}",
                    "track_id": None,
                    "class_id": box.class_id,
                    "class_name": box.class_name,
                    "source": "v2x_zero_shot_target_fusion",
                    "coordinate_frame": "camera_device",
                    "x": float(device_position[0]) if cluster else None,
                    "y": float(device_position[1]) if cluster else None,
                    "z": float(device_position[2]) if cluster else None,
                    "radial_velocity": cluster.mean_radial_velocity if cluster else None,
                    "cluster_id": cluster.cluster_id if cluster else None,
                    "point_indices": cluster.point_indices if cluster else (),
                    "bbox_xyxy": box.bbox_xyxy,
                    "detector_class_id": box.detector_class_id,
                    "detector_class_name": box.detector_class_name,
                    "detector_confidence": box.confidence,
                    "association_anchor_kind": assignment.anchor_kind if assignment else None,
                    "association_anchor_uv": assignment.anchor_uv if assignment else (),
                    "model_name": detector_runtime.get("model_name"),
                    "model_sha256": detector_runtime.get("model_sha256"),
                    "fusion_status": "fused" if cluster else "vision_only",
                    "quality_flags": (
                        ["association_uses_closest_point"]
                        if assignment and assignment.anchor_kind == "closest_point"
                        else ([] if cluster else ["unassociated_radar"])
                    ),
                }
            )
        detector_row = cached_frame_rows[key]
        known_3d_targets = sum(label.class_id is not None for label in frame.labels)
        metric_rows.append(
            {
                **common,
                "detection_count": detector_row["detection_count"],
                "detector_tp": detector_row["detector_tp"],
                "detector_fp": detector_row["detector_fp"],
                "detector_fn": detector_row["detector_fn"],
                "cluster_tp": cluster_metrics.true_positive,
                "cluster_fp": cluster_metrics.false_positive,
                "cluster_fn": cluster_metrics.false_negative,
                "cluster_mean_best_iou": cluster_metrics.mean_best_iou,
                "association_tp": association_metrics.true_positive,
                "association_fp": association_metrics.false_positive,
                "association_fn": association_metrics.false_negative,
                "input_points": len(points),
                "accepted_dynamic_points": len(clustering.filtered_point_indices),
                "rejected_points": len(clustering.rejected_point_indices),
                "clusters": len(clustering.clusters),
                "fused_targets": len(associations.assignments),
                "vision_only_targets": len(boxes) - len(associations.assignments),
                "radar_only_clusters": len(clustering.clusters) - len(associations.assignments),
                "truth_targets_without_radar": known_3d_targets - len(radar_truth),
            }
        )
        if len(visualization_items) < config.visualization_count:
            visualization_items.append((frame, boxes, points, clustering, associations))
    aggregate = _aggregate(metric_rows)
    config_payload = {
        **asdict(config),
        "detections": str(config.detections),
    }
    metrics = {
        "dataset": "v2x-radar-i",
        "split": config.split,
        "vision_source": "detections",
        "aggregate": aggregate,
        "detector_runtime": detector_runtime,
        "config": config_payload,
    }
    report = ValidationReport("v2x-radar-i-fusion-baseline")
    for name, value in aggregate.items():
        if isinstance(value, int):
            report.set_count(name, value)
        else:
            report.set_metric(name, value)
    report.warning(
        "derived_radar_truth",
        "radar point memberships are derived from KITTI 3D boxes for evaluation only",
    )
    destination_path = Path(destination).resolve()
    with CanonicalDatasetWriter(destination_path) as writer:
        writer.write_yaml(
            "dataset.yaml",
            {
                "name": "v2x-radar-i-fusion-baseline",
                "source": str(source_path),
                "split": config.split,
                "camera": "image_2",
                "coordinate_frame": "camera_device",
                "axes": {"x": "right", "y": "forward", "z": "up"},
                "detector_runtime": detector_runtime,
                "config": config_payload,
            },
        )
        _write_table(
            writer.path("tables/radar_clusters.parquet"),
            cluster_rows,
            RADAR_CLUSTER_COLUMNS,
        )
        _write_table(
            writer.path("tables/radar_noise.parquet"),
            noise_rows,
            RADAR_NOISE_COLUMNS,
        )
        _write_table(
            writer.path("tables/association_candidates.parquet"),
            candidate_rows,
            ASSOCIATION_CANDIDATE_COLUMNS,
        )
        _write_table(
            writer.path("tables/associations.parquet"),
            association_rows,
            ASSOCIATION_COLUMNS,
        )
        _write_table(
            writer.path("tables/fused_targets.parquet"),
            target_rows,
            FUSED_TARGET_COLUMNS,
        )
        _write_table(
            writer.path("tables/frame_metrics.parquet"), metric_rows, FRAME_METRIC_COLUMNS
        )
        writer.write_json("metrics.json", metrics)
        for frame, boxes, points, clustering, associations in visualization_items:
            render_fusion_frame(
                frame.camera_path,
                writer.path(f"samples/{frame.frame_id}.png"),
                boxes,
                points,
                clustering,
                associations,
                frame.calibration,
            )
        report.write(writer.staging)
    return destination_path
