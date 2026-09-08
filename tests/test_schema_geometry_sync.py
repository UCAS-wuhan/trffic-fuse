from dataclasses import asdict

import numpy as np
import pytest

from trafficfuse.geometry import transform_points, validate_transform
from trafficfuse.schema import CoordinateFrame, TargetRecord
from trafficfuse.sync import nearest_timestamp_matches, timestamp_to_ns


def test_target_serialization_preserves_missing_values_and_provenance():
    target = TargetRecord(
        scene_id="scene-1",
        device_id="cam-1",
        frame_id="frame-1",
        timestamp_ns=1_000,
        object_id="object-1",
        track_id=None,
        class_id=9,
        class_name="unknown",
        source="model_prediction",
        coordinate_frame=CoordinateFrame.SOURCE_LOCAL_ENU,
        source_class="unmapped-17",
        quality_flags=["calibration_pending"],
    )

    encoded = asdict(target)

    assert encoded["track_id"] is None
    assert encoded["source"] == "model_prediction"
    assert encoded["source_class"] == "unmapped-17"
    assert encoded["quality_flags"] == ["calibration_pending"]


def test_transform_points_applies_rotation_and_translation():
    transform = np.array(
        [
            [0.0, -1.0, 0.0, 10.0],
            [1.0, 0.0, 0.0, 20.0],
            [0.0, 0.0, 1.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    points = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])

    transformed = transform_points(points, transform)

    np.testing.assert_allclose(transformed, [[8.0, 21.0, 33.0], [10.0, 20.0, 30.0]])


def test_validate_transform_rejects_non_rigid_last_row():
    transform = np.eye(4)
    transform[3, 0] = 1.0

    with pytest.raises(ValueError, match="last row"):
        validate_transform(transform)


def test_nearest_timestamp_matching_reports_all_statuses():
    matches = nearest_timestamp_matches(
        camera_ns=[100_000_000, 250_000_000, 900_000_000],
        radar_ns=[90_000_000, 400_000_000],
        tolerance_ns=50_000_000,
    )

    assert [(m.radar_index, m.offset_ns, m.status) for m in matches] == [
        (0, -10_000_000, "matched"),
        (1, 150_000_000, "out_of_tolerance"),
        (1, -500_000_000, "out_of_tolerance"),
    ]


def test_nearest_timestamp_matching_handles_empty_radar_stream():
    matches = nearest_timestamp_matches([100], [], tolerance_ns=50)

    assert matches[0].radar_index is None
    assert matches[0].offset_ns is None
    assert matches[0].status == "missing_radar"


def test_large_integer_timestamp_conversion_is_exact():
    assert timestamp_to_ns(1_760_014_890_301, "ms") == 1_760_014_890_301_000_000
    assert timestamp_to_ns(1_760_014_890_301_234_567, "ns") == 1_760_014_890_301_234_567
