"""V2X-Radar-I calibration, target geometry, and device coordinates."""

from __future__ import annotations

import numpy as np

from trafficfuse.fusion.evaluation import GroundTruthRadarObject
from trafficfuse.v2x.frames import V2XCalibration, V2XLabel


def _homogeneous(transform: np.ndarray) -> np.ndarray:
    matrix = np.asarray(transform, dtype=float)
    if matrix.shape == (4, 4):
        return matrix.copy()
    if matrix.shape not in {(3, 3), (3, 4)}:
        raise ValueError("transform must have shape 3x3, 3x4, or 4x4")
    result = np.eye(4, dtype=float)
    result[: matrix.shape[0], : matrix.shape[1]] = matrix
    return result


def compose_radar_to_camera(calibration: V2XCalibration) -> np.ndarray:
    result = (
        _homogeneous(calibration.rectification)
        @ _homogeneous(calibration.lidar_to_camera)
        @ _homogeneous(calibration.radar_to_lidar)
    )
    if not np.isfinite(result).all():
        raise ValueError("radar-to-camera transform contains non-finite values")
    return result[:3]


def transform_points(points_xyz: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xyz, dtype=float)
    matrix = np.asarray(transform, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if matrix.shape not in {(3, 4), (4, 4)}:
        raise ValueError("point transform must have shape 3x4 or 4x4")
    homogeneous = np.column_stack((points, np.ones(len(points))))
    transformed = homogeneous @ matrix.T
    return transformed[:, :3]


def camera_to_device(camera_points: np.ndarray) -> np.ndarray:
    points = np.asarray(camera_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("camera points must have shape (N, 3)")
    return np.column_stack((points[:, 0], points[:, 2], -points[:, 1]))


def points_in_kitti_box(camera_points: np.ndarray, label: V2XLabel) -> np.ndarray:
    points = np.asarray(camera_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("camera points must have shape (N, 3)")
    height, width, length = label.dimensions_hwl
    if height <= 0 or width <= 0 or length <= 0:
        raise ValueError(f"target {label.target_id} has non-positive dimensions")
    center = np.asarray(label.location_camera_xyz, dtype=float)
    delta = points - center
    cosine = np.cos(label.rotation_y)
    sine = np.sin(label.rotation_y)
    local_from_camera = np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])
    local = delta @ local_from_camera
    tolerance = 1e-6
    return (
        (np.abs(local[:, 0]) <= width / 2 + tolerance)
        & (local[:, 1] >= -height - tolerance)
        & (local[:, 1] <= tolerance)
        & (np.abs(local[:, 2]) <= length / 2 + tolerance)
    )


def derive_radar_truth(
    points: np.ndarray,
    labels: tuple[V2XLabel, ...] | list[V2XLabel],
    calibration: V2XCalibration,
) -> tuple[GroundTruthRadarObject, ...]:
    names = set(points.dtype.names or ())
    if not {"index", "x", "y", "z"}.issubset(names):
        raise ValueError("radar points need index/x/y/z fields for truth derivation")
    radar_xyz = np.column_stack((points["x"], points["y"], points["z"]))
    camera_points = transform_points(radar_xyz, compose_radar_to_camera(calibration))
    result = []
    for label in labels:
        if label.class_id is None:
            continue
        mask = points_in_kitti_box(camera_points, label)
        indices = tuple(int(value) for value in points["index"][mask])
        if indices:
            result.append(GroundTruthRadarObject(label.target_id, indices))
    return tuple(result)
