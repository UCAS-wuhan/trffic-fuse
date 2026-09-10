"""Open3D-independent frame discovery and loading for the V2X viewer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trafficfuse.v2x.frames import (
    V2XCalibration,
    V2XLabel,
    load_v2x_calibration,
    parse_v2x_labels,
)
from trafficfuse.v2x.radar import read_v2x_radar


@dataclass(frozen=True, slots=True)
class ViewerFramePaths:
    frame_id: str
    image_path: Path
    radar_path: Path
    calibration_path: Path
    lidar_path: Path | None
    label_path: Path | None


@dataclass(frozen=True, slots=True)
class ViewerFrameData:
    frame_id: str
    radar_points: np.ndarray
    lidar_xyz: np.ndarray | None
    labels: tuple[V2XLabel, ...]
    calibration: V2XCalibration
    warnings: tuple[str, ...] = ()


def discover_viewer_frames(root: Path | str) -> tuple[ViewerFramePaths, ...]:
    training = Path(root).resolve() / "training"
    image_dir = training / "image_2"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"V2X-Radar-I image directory not found: {image_dir}")
    frames = []
    for image_path in image_dir.iterdir():
        frame_id = image_path.stem
        if (
            not image_path.is_file()
            or image_path.suffix.lower() != ".jpg"
            or len(frame_id) != 6
            or not frame_id.isdecimal()
        ):
            continue
        radar_path = training / "radar" / f"{frame_id}.bin"
        calibration_path = training / "calib" / f"{frame_id}.txt"
        if not radar_path.is_file() or not calibration_path.is_file():
            continue
        lidar_path = training / "velodyne" / f"{frame_id}.bin"
        label_path = training / "label_2" / f"{frame_id}.txt"
        frames.append(
            ViewerFramePaths(
                frame_id=frame_id,
                image_path=image_path,
                radar_path=radar_path,
                calibration_path=calibration_path,
                lidar_path=lidar_path if lidar_path.is_file() else None,
                label_path=label_path if label_path.is_file() else None,
            )
        )
    frames.sort(key=lambda frame: int(frame.frame_id))
    if not frames:
        raise ValueError("no complete V2X-Radar-I viewer frames found")
    return tuple(frames)


def find_viewer_frame(
    frames: tuple[ViewerFramePaths, ...], frame_id: str
) -> ViewerFramePaths:
    for frame in frames:
        if frame.frame_id == frame_id:
            return frame
    raise ValueError(f"frame {frame_id} is not available")


def read_v2x_lidar(path: Path | str) -> np.ndarray:
    lidar_path = Path(path)
    values = np.fromfile(lidar_path, dtype="<f4")
    if values.size == 0 or values.size % 4:
        raise ValueError(f"LiDAR BIN float count must be a non-zero multiple of 4: {lidar_path}")
    matrix = values.reshape(-1, 4)
    placeholder = np.isnan(matrix[:, :3]).all(axis=1) & (matrix[:, 3] == 0)
    matrix = matrix[~placeholder]
    if not len(matrix) or not np.isfinite(matrix).all():
        raise ValueError(f"LiDAR BIN contains non-finite values: {lidar_path}")
    return matrix[:, :3].astype(np.float64, copy=True)


def load_viewer_frame(paths: ViewerFramePaths) -> ViewerFrameData:
    radar_points = read_v2x_radar(paths.radar_path)
    calibration = load_v2x_calibration(paths.calibration_path)
    labels = parse_v2x_labels(paths.label_path) if paths.label_path is not None else ()
    warnings = []
    lidar_xyz = None
    if paths.lidar_path is None:
        warnings.append(f"LiDAR 文件不存在：帧 {paths.frame_id}")
    else:
        try:
            lidar_xyz = read_v2x_lidar(paths.lidar_path)
        except (OSError, ValueError) as exc:
            warnings.append(f"LiDAR 已关闭：{exc}")
    return ViewerFrameData(
        frame_id=paths.frame_id,
        radar_points=radar_points,
        lidar_xyz=lidar_xyz,
        labels=labels,
        calibration=calibration,
        warnings=tuple(warnings),
    )
