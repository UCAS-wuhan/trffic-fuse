from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trafficfuse.adapters import get_adapter
from trafficfuse.adapters.base import ConversionOptions
from trafficfuse.fusion.association import project_radar_to_image
from trafficfuse.v2x.frames import (
    iter_v2x_frames,
    load_v2x_calibration,
    parse_v2x_labels,
)


def _write_calibration(path):
    path.write_text(
        "P2: 1000 0 768 0 0 1000 432 0 0 0 1 0\n"
        "R0_rect: 1 0 0 0 1 0 0 0 1\n"
        "Tr_velo_to_cam: 1 0 0 0 0 1 0 2 0 0 1 0\n"
        "Tr_radar_to_velo: 1 0 0 1 0 1 0 0 0 0 1 0\n",
        encoding="utf-8",
    )


def _write_frame(root, frame_id):
    training = root / "training"
    for camera in ("image_1", "image_2", "image_3"):
        (training / camera / f"{frame_id}.jpg").write_bytes(b"jpeg")
    np.array([[3.0, 4.0, 0.0, 5.0, -2.0]], dtype="<f4").tofile(
        training / "radar" / f"{frame_id}.bin"
    )
    np.array([[1.0, 2.0, 3.0, 4.0]], dtype="<f4").tofile(training / "velodyne" / f"{frame_id}.bin")
    _write_calibration(training / "calib" / f"{frame_id}.txt")
    (training / "label_2" / f"{frame_id}.txt").write_text(
        "Pedestrain 0 0 0 10 20 30 40 1.7 .6 .5 1 2 20 .1 42\n",
        encoding="utf-8",
    )


@pytest.fixture
def v2x_fixture(tmp_path):
    training = tmp_path / "training"
    for name in ("image_1", "image_2", "image_3", "radar", "velodyne", "calib", "label_2"):
        (training / name).mkdir(parents=True)
    (tmp_path / "ImageSets").mkdir()
    _write_frame(tmp_path, "000001")
    _write_frame(tmp_path, "000002")
    (tmp_path / "ImageSets" / "val.txt").write_text("000002\n000001\n", encoding="utf-8")
    return tmp_path


def test_parse_v2x_labels_preserves_target_id_and_filters_placeholder(tmp_path):
    path = tmp_path / "000001.txt"
    path.write_text(
        "Pedestrain 0 0 0 10 20 30 40 1.7 .6 .5 1 2 20 .1 42\n"
        "Car 0 1 0 0 0 200 200 1.5 1.8 4.2 2 2 30 .2 43\n",
        encoding="utf-8",
    )

    labels = parse_v2x_labels(path, image_size=(1536, 864))

    assert labels[0].target_id == 42
    assert labels[0].class_name == "pedestrian"
    assert labels[0].is_visible_2d is True
    assert labels[0].score is None
    assert labels[1].target_id == 43
    assert labels[1].is_visible_2d is False


def test_parse_v2x_labels_clips_visible_boxes_to_image(tmp_path):
    path = tmp_path / "000001.txt"
    path.write_text(
        "Car 0 0 0 -10 20 1600 900 1.5 1.8 4.2 2 2 30 .2 43\n",
        encoding="utf-8",
    )

    label = parse_v2x_labels(path, image_size=(1536, 864))[0]

    assert label.bbox_xyxy == (0.0, 20.0, 1536.0, 864.0)
    assert label.is_visible_2d is True


def test_load_v2x_calibration_composes_radar_to_camera_in_sensor_order(tmp_path):
    path = tmp_path / "calib.txt"
    _write_calibration(path)

    calibration = load_v2x_calibration(path)

    assert calibration.projection.shape == (3, 4)
    assert calibration.radar_to_camera.shape == (3, 4)
    assert calibration.radar_to_camera[:, 3] == pytest.approx([1.0, 2.0, 0.0])


def test_load_v2x_calibration_preserves_non_commuting_full_projection_chain(tmp_path):
    path = tmp_path / "calib.txt"
    path.write_text(
        "P2: 100 0 50 10 0 100 40 20 0 0 1 0\n"
        "R0_rect: 0 -1 0 1 0 0 0 0 1\n"
        "Tr_velo_to_cam: 0 -1 0 4 0 0 -1 5 1 0 0 6\n"
        "Tr_radar_to_velo: 0 -1 0 1 1 0 0 2 0 0 1 3\n",
        encoding="utf-8",
    )

    calibration = load_v2x_calibration(path)
    uv = project_radar_to_image(
        np.array([[2.0, 1.0, 3.0]]),
        calibration.radar_to_camera,
        calibration.projection,
    )

    np.testing.assert_allclose(
        calibration.radar_to_camera,
        [[0.0, 0.0, 1.0, -2.0], [-1.0, 0.0, 0.0, 2.0], [0.0, -1.0, 0.0, 7.0]],
    )
    assert uv[0] == pytest.approx([410.0 / 6.0, 260.0 / 6.0])


def test_iter_v2x_frames_obeys_imageset_order(v2x_fixture):
    frames = iter_v2x_frames(v2x_fixture, split="val")

    assert [frame.frame_id for frame in frames] == ["000002", "000001"]
    assert frames[0].camera_path.name == "000002.jpg"
    assert frames[0].radar_path.name == "000002.bin"
    assert [path.parent.name for path in frames[0].auxiliary_camera_paths] == [
        "image_1",
        "image_3",
    ]


def test_iter_v2x_frames_reports_missing_member(v2x_fixture):
    (v2x_fixture / "training" / "radar" / "000001.bin").unlink()

    with pytest.raises(FileNotFoundError, match="000001.*radar"):
        iter_v2x_frames(v2x_fixture, split="val")


def test_iter_v2x_frames_rejects_duplicate_ids(v2x_fixture):
    (v2x_fixture / "ImageSets" / "val.txt").write_text("000001\n000001\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate frame id.*000001"):
        iter_v2x_frames(v2x_fixture, split="val")


def test_real_layout_adapter_converts_bin_points_and_target_ids(v2x_fixture, tmp_path):
    output = tmp_path / "normalized"

    get_adapter("v2x-radar-i").convert(v2x_fixture, output, ConversionOptions())

    points = pd.read_parquet(output / "tables" / "radar_points.parquet")
    targets = pd.read_parquet(output / "tables" / "source_targets.parquet")
    frames = pd.read_parquet(output / "tables" / "camera_frames.parquet")
    assert len(points) == 2
    assert set(points["radial_velocity"]) == {-2.0}
    assert targets["source_object_id"].tolist() == ["42", "42"]
    assert frames["frame_id"].tolist() == ["000002", "000001"]
    assert set(frames["device_id"]) == {"image_2"}
