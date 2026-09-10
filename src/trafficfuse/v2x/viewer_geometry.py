"""Pure geometry preparation for the V2X-Radar-I Open3D viewer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trafficfuse.v2x.frames import V2XCalibration, V2XLabel
from trafficfuse.v2x.geometry import camera_to_device, transform_points

_BOX_LINES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)

_CLASS_COLORS = {
    "car": (0.15, 0.85, 0.25),
    "truck": (1.0, 0.55, 0.1),
    "bus": (0.95, 0.8, 0.1),
    "van": (0.65, 0.4, 1.0),
    "pedestrian": (1.0, 0.25, 0.7),
    "cyclist": (0.15, 0.85, 0.9),
    "motorcyclist": (0.1, 0.55, 1.0),
}


@dataclass(frozen=True, slots=True)
class LabelBoxGeometry:
    target_id: int
    class_name: str
    corners_device: np.ndarray
    lines: tuple[tuple[int, int], ...]
    color_rgb: tuple[float, float, float]
    center_device: tuple[float, float, float]
    text: str


def _validated_xyz(points_xyz: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_xyz must have shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points_xyz must contain only finite values")
    return points


def _homogeneous(transform: np.ndarray) -> np.ndarray:
    matrix = np.asarray(transform, dtype=float)
    if matrix.shape not in {(3, 3), (3, 4), (4, 4)}:
        raise ValueError("transform must have shape 3x3, 3x4, or 4x4")
    result = np.eye(4, dtype=float)
    result[: matrix.shape[0], : matrix.shape[1]] = matrix
    return result


def radar_xyz_to_device(
    points_xyz: np.ndarray, calibration: V2XCalibration
) -> np.ndarray:
    """Transform radar XYZ through the dataset calibration into device coordinates."""
    points = _validated_xyz(points_xyz)
    camera = transform_points(points, calibration.radar_to_camera)
    return camera_to_device(camera)


def lidar_xyz_to_device(
    points_xyz: np.ndarray, calibration: V2XCalibration
) -> np.ndarray:
    """Transform raw Velodyne XYZ into the rectified camera/device frame."""
    points = _validated_xyz(points_xyz)
    lidar_to_rectified_camera = _homogeneous(calibration.rectification) @ _homogeneous(
        calibration.lidar_to_camera
    )
    camera = transform_points(points, lidar_to_rectified_camera)
    return camera_to_device(camera)


def radial_velocity_colors(rates: np.ndarray, limit_mps: float) -> np.ndarray:
    """Map signed radial velocity to blue-neutral-red RGB colors."""
    velocity = np.asarray(rates, dtype=float)
    if velocity.ndim != 1:
        raise ValueError("rates must have shape (N,)")
    if not np.isfinite(velocity).all():
        raise ValueError("rates must contain only finite values")
    if not np.isfinite(limit_mps) or limit_mps <= 0:
        raise ValueError("limit_mps must be finite and positive")

    normalized = np.clip(velocity / limit_mps, -1.0, 1.0)
    neutral = np.array([0.75, 0.75, 0.75])
    blue = np.array([0.1, 0.35, 1.0])
    red = np.array([1.0, 0.15, 0.1])
    colors = np.repeat(neutral[None, :], len(velocity), axis=0)
    negative = normalized < 0
    positive = normalized > 0
    colors[negative] = (
        neutral + (-normalized[negative, None]) * (blue - neutral)
    )
    colors[positive] = neutral + normalized[positive, None] * (red - neutral)
    return colors


def label_box_geometry(label: V2XLabel) -> LabelBoxGeometry:
    """Build one KITTI annotation box explicitly in camera-device coordinates."""
    height, width, length = label.dimensions_hwl
    dimensions = np.asarray((height, width, length), dtype=float)
    location = np.asarray(label.location_camera_xyz, dtype=float)
    if not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError(f"target {label.target_id} has invalid dimensions")
    if not np.isfinite(location).all() or not np.isfinite(label.rotation_y):
        raise ValueError(f"target {label.target_id} has non-finite box geometry")

    x = np.array([-length / 2, length / 2, length / 2, -length / 2] * 2)
    y = np.array([0.0] * 4 + [-height] * 4)
    z = np.array([-width / 2, -width / 2, width / 2, width / 2] * 2)
    local = np.column_stack((x, y, z))
    cosine = np.cos(label.rotation_y)
    sine = np.sin(label.rotation_y)
    rotation = np.array(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]]
    )
    camera_corners = local @ rotation.T + location
    corners_device = camera_to_device(camera_corners)
    center = tuple(float(value) for value in corners_device.mean(axis=0))
    color = _CLASS_COLORS.get(label.class_name, (0.7, 0.7, 0.7))
    text = (
        f"{label.class_name} #{label.target_id} | "
        f"L{length:.2f} W{width:.2f} H{height:.2f} | "
        f"X{center[0]:.2f} Y{center[1]:.2f} Z{center[2]:.2f} | "
        f"ry_src {label.rotation_y:.2f}"
    )
    return LabelBoxGeometry(
        target_id=label.target_id,
        class_name=label.class_name,
        corners_device=corners_device,
        lines=_BOX_LINES,
        color_rgb=color,
        center_device=center,
        text=text,
    )
