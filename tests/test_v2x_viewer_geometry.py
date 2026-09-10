import math

import numpy as np
import pytest

from trafficfuse.v2x.frames import V2XCalibration, V2XLabel
from trafficfuse.v2x.viewer_geometry import (
    label_box_geometry,
    lidar_xyz_to_device,
    radar_xyz_to_device,
    radial_velocity_colors,
)


def _calibration() -> V2XCalibration:
    rectification = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    lidar_to_camera = np.array(
        [[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3]], dtype=float
    )
    radar_to_camera = np.array(
        [[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 30]], dtype=float
    )
    return V2XCalibration(
        projection=np.zeros((3, 4)),
        rectification=rectification,
        lidar_to_camera=lidar_to_camera,
        radar_to_lidar=np.zeros((3, 4)),
        radar_to_camera=radar_to_camera,
    )


def _label(rotation_y: float = 0.0) -> V2XLabel:
    return V2XLabel(
        target_id=20,
        source_class="Car",
        class_id=0,
        class_name="car",
        bbox_xyxy=(0, 0, 100, 100),
        dimensions_hwl=(2, 2, 4),
        location_camera_xyz=(0, 2, 10),
        rotation_y=rotation_y,
        is_visible_2d=True,
        truncated=0,
        occluded=0,
        alpha=0,
    )


def test_radar_and_lidar_transform_to_device_with_full_calibration_chain():
    calibration = _calibration()
    points = np.array([[1.0, 2.0, 3.0]])

    radar = radar_xyz_to_device(points, calibration)
    lidar = lidar_xyz_to_device(points, calibration)

    np.testing.assert_allclose(radar, [[8.0, 33.0, -21.0]])
    np.testing.assert_allclose(lidar, [[-4.0, 6.0, -2.0]])


@pytest.mark.parametrize("bad", [np.zeros((2, 2)), np.array([[1.0, np.nan, 3.0]])])
def test_point_transforms_reject_invalid_xyz(bad):
    with pytest.raises(ValueError, match="points_xyz"):
        radar_xyz_to_device(bad, _calibration())


def test_radial_velocity_colors_are_diverging_and_clipped():
    colors = radial_velocity_colors(np.array([-20, -10, 0, 10, 20]), 10)

    np.testing.assert_allclose(colors[0], [0.1, 0.35, 1.0])
    np.testing.assert_allclose(colors[1], [0.1, 0.35, 1.0])
    np.testing.assert_allclose(colors[2], [0.75, 0.75, 0.75])
    np.testing.assert_allclose(colors[3], [1.0, 0.15, 0.1])
    np.testing.assert_allclose(colors[4], [1.0, 0.15, 0.1])
    assert np.all((colors >= 0) & (colors <= 1))


@pytest.mark.parametrize("limit", [0, -1, math.inf, math.nan])
def test_radial_velocity_colors_reject_invalid_limit(limit):
    with pytest.raises(ValueError, match="limit_mps"):
        radial_velocity_colors(np.array([0.0]), limit)


def test_radial_velocity_colors_reject_non_finite_rates():
    with pytest.raises(ValueError, match="rates"):
        radial_velocity_colors(np.array([math.nan]), 10)


def test_label_box_uses_device_center_dimensions_and_twelve_edges():
    geometry = label_box_geometry(_label())

    np.testing.assert_allclose(geometry.center_device, [0, 10, -1])
    np.testing.assert_allclose(geometry.corners_device[:, 0].min(), -2)
    np.testing.assert_allclose(geometry.corners_device[:, 0].max(), 2)
    np.testing.assert_allclose(geometry.corners_device[:, 1].min(), 9)
    np.testing.assert_allclose(geometry.corners_device[:, 1].max(), 11)
    np.testing.assert_allclose(geometry.corners_device[:, 2].min(), -2)
    np.testing.assert_allclose(geometry.corners_device[:, 2].max(), 0)
    assert len(geometry.lines) == 12
    assert geometry.target_id == 20
    assert "car #20" in geometry.text
    assert "L4.00 W2.00 H2.00" in geometry.text
    assert "X0.00 Y10.00 Z-1.00" in geometry.text
    assert "ry_src 0.00" in geometry.text


def test_label_box_rotation_swaps_length_and_width_ground_extents():
    geometry = label_box_geometry(_label(math.pi / 2))

    np.testing.assert_allclose(np.ptp(geometry.corners_device[:, 0]), 2)
    np.testing.assert_allclose(np.ptp(geometry.corners_device[:, 1]), 4)


def test_label_box_rejects_non_positive_dimensions():
    label = _label()
    invalid = V2XLabel(
        **{
            field: getattr(label, field)
            for field in label.__dataclass_fields__
            if field not in {"dimensions_hwl", "score"}
        },
        dimensions_hwl=(0, 2, 4),
    )
    with pytest.raises(ValueError, match="target 20"):
        label_box_geometry(invalid)
