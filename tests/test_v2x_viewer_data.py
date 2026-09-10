from pathlib import Path

import numpy as np
import pytest

from trafficfuse.v2x.viewer_data import (
    discover_viewer_frames,
    find_viewer_frame,
    load_viewer_frame,
    read_v2x_lidar,
)


def _write_calibration(path: Path) -> None:
    path.write_text(
        "P2: 100 0 20 0 0 100 20 0 0 0 1 0\n"
        "R0_rect: 1 0 0 0 1 0 0 0 1\n"
        "Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "Tr_radar_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0\n",
        encoding="utf-8",
    )


def _viewer_root(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    training = root / "training"
    for name in ("image_2", "radar", "calib", "velodyne", "label_2"):
        (training / name).mkdir(parents=True)
    for frame_id in ("000010", "000002", "000001"):
        (training / "image_2" / f"{frame_id}.jpg").write_bytes(b"image")
    radar = np.array([[0.0, 0.0, 10.0, 10.0, 1.0]], dtype="<f4")
    for frame_id in ("000001", "000010"):
        radar.tofile(training / "radar" / f"{frame_id}.bin")
        _write_calibration(training / "calib" / f"{frame_id}.txt")
    return root


def test_discover_viewer_frames_uses_complete_numeric_directory_order(tmp_path):
    root = _viewer_root(tmp_path)
    (root / "training/image_2/000001.png").write_bytes(b"duplicate extension")

    frames = discover_viewer_frames(root)

    assert [frame.frame_id for frame in frames] == ["000001", "000010"]
    assert frames[0].lidar_path is None
    assert frames[0].label_path is None
    assert find_viewer_frame(frames, "000010").frame_id == "000010"
    with pytest.raises(ValueError, match="frame 000002 is not available"):
        find_viewer_frame(frames, "000002")


def test_read_v2x_lidar_returns_xyz_and_rejects_invalid_layout(tmp_path):
    path = tmp_path / "points.bin"
    np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype="<f4").tofile(path)

    xyz = read_v2x_lidar(path)

    np.testing.assert_allclose(xyz, [[1, 2, 3], [5, 6, 7]])
    assert xyz.dtype == np.float64
    invalid = tmp_path / "invalid.bin"
    np.array([1, 2, 3], dtype="<f4").tofile(invalid)
    with pytest.raises(ValueError, match="invalid.bin"):
        read_v2x_lidar(invalid)


def test_read_v2x_lidar_discards_dataset_nan_placeholder_rows(tmp_path):
    path = tmp_path / "padded.bin"
    np.array(
        [[1, 2, 3, 4], [np.nan, np.nan, np.nan, 0], [5, 6, 7, 8]],
        dtype="<f4",
    ).tofile(path)

    xyz = read_v2x_lidar(path)

    np.testing.assert_allclose(xyz, [[1, 2, 3], [5, 6, 7]])


def test_read_v2x_lidar_rejects_partial_non_finite_rows(tmp_path):
    path = tmp_path / "partial.bin"
    np.array([[np.nan, 2, 3, 0]], dtype="<f4").tofile(path)

    with pytest.raises(ValueError, match="partial.bin"):
        read_v2x_lidar(path)


def test_load_viewer_frame_allows_missing_optional_data(tmp_path):
    paths = discover_viewer_frames(_viewer_root(tmp_path))[0]

    data = load_viewer_frame(paths)

    assert data.frame_id == "000001"
    assert data.lidar_xyz is None
    assert data.labels == ()
    assert len(data.warnings) == 1
    assert "LiDAR 文件不存在" in data.warnings[0]


def test_load_viewer_frame_degrades_malformed_lidar_to_warning(tmp_path):
    root = _viewer_root(tmp_path)
    np.array([1, 2, 3], dtype="<f4").tofile(root / "training/velodyne/000001.bin")
    paths = discover_viewer_frames(root)[0]

    data = load_viewer_frame(paths)

    assert data.lidar_xyz is None
    assert len(data.warnings) == 1
    assert "LiDAR" in data.warnings[0]


def test_load_viewer_frame_degrades_lidar_removed_after_discovery(tmp_path):
    root = _viewer_root(tmp_path)
    lidar = root / "training/velodyne/000001.bin"
    np.array([[1, 2, 3, 4]], dtype="<f4").tofile(lidar)
    paths = discover_viewer_frames(root)[0]
    lidar.unlink()

    data = load_viewer_frame(paths)

    assert data.lidar_xyz is None
    assert "LiDAR 已关闭" in data.warnings[0]
