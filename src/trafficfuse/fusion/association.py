"""Calibrated radar projection and deterministic target-level association."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from trafficfuse.fusion.clustering import Cluster


@dataclass(frozen=True, slots=True)
class VisionBox:
    box_index: int
    det_id: int | None
    bbox_xyxy: tuple[float, float, float, float]
    source_class_id: int
    class_name: str
    track_id: str | None
    confidence: float | None = None
    class_id: int | None = None
    detector_class_id: int | None = None
    detector_class_name: str | None = None


@dataclass(frozen=True, slots=True)
class AssociationCandidate:
    cluster_id: int
    box_index: int
    det_id: int | None
    cost: float
    centroid_uv: tuple[float, float]
    closest_uv: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Association:
    cluster_id: int
    box_index: int
    det_id: int | None
    cost: float
    anchor_kind: str = "centroid"
    anchor_uv: tuple[float, float] = (float("nan"), float("nan"))


@dataclass(frozen=True, slots=True)
class AssociationResult:
    assignments: tuple[Association, ...]
    candidates: tuple[AssociationCandidate, ...]
    unmatched_cluster_ids: tuple[int, ...]
    unmatched_box_indices: tuple[int, ...]


def association_anchor_xyz(
    cluster: Cluster, association: Association
) -> tuple[float, float, float]:
    if cluster.cluster_id != association.cluster_id:
        raise ValueError("cluster and association IDs do not match")
    if association.anchor_kind == "centroid":
        return cluster.centroid_xyz
    if association.anchor_kind == "closest_point":
        return cluster.closest_point_xyz
    raise ValueError(f"unknown association anchor kind: {association.anchor_kind}")


def _camera_points(points_xyz: np.ndarray, radar_to_camera: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xyz, dtype=float)
    transform = np.asarray(radar_to_camera, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if transform.shape != (3, 4) or not np.isfinite(transform).all():
        raise ValueError("radar_to_camera must be a finite 3x4 matrix")
    homogeneous = np.column_stack((points, np.ones(len(points))))
    return homogeneous @ transform.T


def project_radar_to_image(
    points_xyz: np.ndarray, radar_to_camera: np.ndarray, camera_intrinsics: np.ndarray
) -> np.ndarray:
    camera = _camera_points(points_xyz, radar_to_camera)
    intrinsics = np.asarray(camera_intrinsics, dtype=float)
    if intrinsics.shape not in {(3, 3), (3, 4)} or not np.isfinite(intrinsics).all():
        raise ValueError("camera_intrinsics must be a finite 3x3 or 3x4 matrix")
    projection_input = (
        camera if intrinsics.shape == (3, 3) else np.column_stack((camera, np.ones(len(camera))))
    )
    projected = projection_input @ intrinsics.T
    result = np.full((len(camera), 2), np.nan, dtype=float)
    valid = np.isfinite(projected).all(axis=1) & (camera[:, 2] > 1e-9)
    result[valid] = projected[valid, :2] / projected[valid, 2, None]
    return result


def radar_to_device(points_xyz: np.ndarray, radar_to_camera: np.ndarray) -> np.ndarray:
    camera = _camera_points(points_xyz, radar_to_camera)
    return np.column_stack((camera[:, 0], camera[:, 2], -camera[:, 1]))


def expand_bbox(
    bbox_xyxy: tuple[float, float, float, float], scale: float
) -> tuple[float, float, float, float]:
    if scale < 1:
        raise ValueError("box expansion must be at least 1")
    x0, y0, x1, y1 = (float(value) for value in bbox_xyxy)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("bbox must have positive width and height")
    center_x = (x0 + x1) / 2
    center_y = (y0 + y1) / 2
    half_width = (x1 - x0) * scale / 2
    half_height = (y1 - y0) * scale / 2
    return (
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )


def _inside(point: np.ndarray, bbox: tuple[float, float, float, float]) -> bool:
    return bool(
        np.isfinite(point).all()
        and bbox[0] <= point[0] <= bbox[2]
        and bbox[1] <= point[1] <= bbox[3]
    )


def associate_clusters_to_boxes(
    clusters: list[Cluster] | tuple[Cluster, ...],
    boxes: list[VisionBox] | tuple[VisionBox, ...],
    radar_to_camera: np.ndarray,
    camera_intrinsics: np.ndarray,
    box_expansion: float = 1.2,
) -> AssociationResult:
    if not clusters or not boxes:
        return AssociationResult(
            (),
            (),
            tuple(cluster.cluster_id for cluster in clusters),
            tuple(box.box_index for box in boxes),
        )
    centroid_uv = project_radar_to_image(
        np.asarray([cluster.centroid_xyz for cluster in clusters]),
        radar_to_camera,
        camera_intrinsics,
    )
    closest_uv = project_radar_to_image(
        np.asarray([cluster.closest_point_xyz for cluster in clusters]),
        radar_to_camera,
        camera_intrinsics,
    )
    invalid_cost = 1e9
    costs = np.full((len(clusters), len(boxes)), invalid_cost, dtype=float)
    anchors: dict[tuple[int, int], tuple[str, tuple[float, float]]] = {}
    candidates = []
    for cluster_index, cluster in enumerate(clusters):
        for box_position, box in enumerate(boxes):
            expanded = expand_bbox(box.bbox_xyxy, box_expansion)
            centroid_inside = _inside(centroid_uv[cluster_index], expanded)
            closest_inside = _inside(closest_uv[cluster_index], expanded)
            if not (centroid_inside or closest_inside):
                continue
            x0, y0, x1, y1 = box.bbox_xyxy
            center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            size = np.array([x1 - x0, y1 - y0])
            projected = centroid_uv[cluster_index] if centroid_inside else closest_uv[cluster_index]
            anchor_kind = "centroid" if centroid_inside else "closest_point"
            anchor_uv = tuple(float(value) for value in projected)
            cost = float(np.linalg.norm((projected - center) / size))
            costs[cluster_index, box_position] = cost
            anchors[(cluster_index, box_position)] = (anchor_kind, anchor_uv)
            candidates.append(
                AssociationCandidate(
                    cluster.cluster_id,
                    box.box_index,
                    box.det_id,
                    cost,
                    tuple(float(value) for value in centroid_uv[cluster_index]),
                    tuple(float(value) for value in closest_uv[cluster_index]),
                )
            )
    row_indices, column_indices = linear_sum_assignment(costs)
    assignments = []
    for row, column in zip(row_indices, column_indices, strict=True):
        if costs[row, column] >= invalid_cost:
            continue
        anchor_kind, anchor_uv = anchors[(int(row), int(column))]
        assignments.append(
            Association(
                clusters[row].cluster_id,
                boxes[column].box_index,
                boxes[column].det_id,
                float(costs[row, column]),
                anchor_kind,
                anchor_uv,
            )
        )
    assignments.sort(key=lambda item: (item.cluster_id, item.box_index))
    assigned_clusters = {item.cluster_id for item in assignments}
    assigned_boxes = {item.box_index for item in assignments}
    return AssociationResult(
        tuple(assignments),
        tuple(candidates),
        tuple(
            cluster.cluster_id
            for cluster in clusters
            if cluster.cluster_id not in assigned_clusters
        ),
        tuple(box.box_index for box in boxes if box.box_index not in assigned_boxes),
    )
