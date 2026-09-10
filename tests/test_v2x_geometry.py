from __future__ import annotations

import numpy as np
import pytest

from trafficfuse.fusion.association import project_radar_to_image
from trafficfuse.v2x.frames import V2XCalibration, V2XLabel
from trafficfuse.v2x.geometry import (
    camera_to_device,
    compose_radar_to_camera,
    derive_radar_truth,
    points_in_kitti_box,
    transform_points,
)
from trafficfuse.v2x.radar import RADAR_DTYPE


def _translate(x, y, z):
    result = np.eye(4)
    result[:3, 3] = [x, y, z]
    return result


def _calibration():
    rectification = np.eye(3)
    lidar_to_camera = _translate(0, 2, 0)[:3]
    radar_to_lidar = _translate(1, 0, 0)[:3]
    return V2XCalibration(
        projection=np.array([[100.0, 0, 50, 0], [0, 100, 40, 0], [0, 0, 1, 0]]),
        rectification=rectification,
        lidar_to_camera=lidar_to_camera,
        radar_to_lidar=radar_to_lidar,
        radar_to_camera=(_translate(0, 2, 0) @ _translate(1, 0, 0))[:3],
    )


def _label(target_id=42, rotation_y=0.0):
    return V2XLabel(
        target_id=target_id,
        source_class="Car",
        class_id=0,
        class_name="car",
        bbox_xyxy=(10.0, 20.0, 30.0, 40.0),
        dimensions_hwl=(2.0, 2.0, 4.0),
        location_camera_xyz=(0.0, 2.0, 10.0),
        rotation_y=rotation_y,
        is_visible_2d=True,
        truncated=0.0,
        occluded=0,
        alpha=0.0,
    )


def test_compose_radar_to_camera_uses_rectification_lidar_and_radar_order():
    transform = compose_radar_to_camera(_calibration())

    point = transform_points(np.array([[0.0, 0.0, 0.0]]), transform)

    assert point[0] == pytest.approx([1.0, 2.0, 0.0])


def test_full_projection_chain_uses_non_commuting_transform_order():
    radar_to_lidar = np.array(
        [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 1.0, 3.0]]
    )
    lidar_to_camera = np.array(
        [[0.0, -1.0, 0.0, 4.0], [0.0, 0.0, -1.0, 5.0], [1.0, 0.0, 0.0, 6.0]]
    )
    rectification = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    projection = np.array(
        [[100.0, 0.0, 50.0, 10.0], [0.0, 100.0, 40.0, 20.0], [0.0, 0.0, 1.0, 0.0]]
    )
    calibration = V2XCalibration(
        projection=projection,
        rectification=rectification,
        lidar_to_camera=lidar_to_camera,
        radar_to_lidar=radar_to_lidar,
        radar_to_camera=np.zeros((3, 4)),
    )

    transform = compose_radar_to_camera(calibration)
    camera_point = transform_points(np.array([[2.0, 1.0, 3.0]]), transform)
    uv = project_radar_to_image(np.array([[2.0, 1.0, 3.0]]), transform, projection)

    # Hand chain: radar -> (0,4,6) lidar -> (0,-1,6) camera -> (1,0,6) rectified.
    assert camera_point[0] == pytest.approx([1.0, 0.0, 6.0])
    assert uv[0] == pytest.approx([410.0 / 6.0, 260.0 / 6.0])


def test_points_in_kitti_box_uses_bottom_center():
    points = np.array([[0.0, 1.0, 10.0], [0.0, 3.1, 10.0], [3.0, 1.0, 10.0]])

    inside = points_in_kitti_box(points, _label())

    assert inside.tolist() == [True, False, False]


def test_points_in_kitti_box_applies_y_axis_rotation():
    points = np.array([[1.5, 1.0, 10.0], [0.0, 1.0, 11.5]])

    inside = points_in_kitti_box(points, _label(rotation_y=np.pi / 2))

    assert inside.tolist() == [True, False]


def test_camera_to_device_uses_right_forward_up_axes():
    device = camera_to_device(np.array([[2.0, 3.0, 10.0]]))

    assert device[0] == pytest.approx([2.0, 10.0, -3.0])


def test_projection_accepts_full_kitti_p2_matrix():
    uv = project_radar_to_image(
        np.array([[0.0, 0.0, 10.0]]),
        np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]),
        np.array([[100.0, 0, 50, 0], [0, 100, 40, 0], [0, 0, 1, 0]]),
    )

    assert uv[0] == pytest.approx([50.0, 40.0])


def test_derive_radar_truth_returns_exact_source_point_indices():
    points = np.empty(3, dtype=RADAR_DTYPE)
    points["index"] = [5, 6, 7]
    points["x"] = [0.0, 0.5, 4.0]
    points["y"] = [0.0, 0.0, 0.0]
    points["z"] = [10.0, 10.0, 10.0]
    points["range"] = np.sqrt(points["x"] ** 2 + points["z"] ** 2)
    points["range_rate"] = 1.0
    calibration = V2XCalibration(
        projection=np.eye(3, 4),
        rectification=np.eye(3),
        lidar_to_camera=np.eye(4)[:3],
        radar_to_lidar=np.eye(4)[:3],
        radar_to_camera=np.eye(4)[:3],
    )

    truth = derive_radar_truth(points, (_label(),), calibration)

    assert len(truth) == 1
    assert truth[0].det_id == 42
    assert truth[0].point_indices == (5, 6)
