"""Strict V2X-Radar-I frame, label, and calibration readers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_CLASS_MAP = {
    "car": (0, "car"),
    "truck": (1, "truck"),
    "bus": (2, "bus"),
    "van": (3, "van"),
    "pedestrian": (4, "pedestrian"),
    "pedestrain": (4, "pedestrian"),
    "cyclist": (5, "cyclist"),
    "motorcyclist": (6, "motorcyclist"),
}


@dataclass(frozen=True, slots=True)
class V2XLabel:
    target_id: int
    source_class: str
    class_id: int | None
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    dimensions_hwl: tuple[float, float, float]
    location_camera_xyz: tuple[float, float, float]
    rotation_y: float
    is_visible_2d: bool
    truncated: float
    occluded: int
    alpha: float
    score: float | None = None


@dataclass(frozen=True, slots=True)
class V2XCalibration:
    projection: np.ndarray
    rectification: np.ndarray
    lidar_to_camera: np.ndarray
    radar_to_lidar: np.ndarray
    radar_to_camera: np.ndarray


@dataclass(frozen=True, slots=True)
class V2XFrame:
    scene_id: str
    frame_id: str
    camera_path: Path
    auxiliary_camera_paths: tuple[Path, Path]
    radar_path: Path
    lidar_path: Path
    label_path: Path
    calibration_path: Path
    labels: tuple[V2XLabel, ...]
    calibration: V2XCalibration
    camera_timestamp_ns: int | None = None
    radar_timestamp_ns: int | None = None


def map_v2x_class(source_class: str) -> tuple[int | None, str]:
    return _CLASS_MAP.get(source_class.strip().lower(), (None, "unknown"))


def parse_v2x_labels(
    path: Path | str, image_size: tuple[int, int] = (1536, 864)
) -> tuple[V2XLabel, ...]:
    label_path = Path(path)
    image_width, image_height = image_size
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    labels = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        values = line.split()
        if not values:
            continue
        if len(values) != 16:
            raise ValueError(
                f"V2X label must contain class, 14 KITTI values, and target id "
                f"at {label_path}:{line_number}; got {len(values)} fields"
            )
        try:
            numeric = [float(value) for value in values[1:15]]
            target_value = float(values[15])
        except ValueError as exc:
            raise ValueError(f"invalid numeric V2X label at {label_path}:{line_number}") from exc
        target_id = int(target_value)
        if target_value != target_id:
            raise ValueError(f"target id must be an integer at {label_path}:{line_number}")
        source_class = values[0]
        class_id, class_name = map_v2x_class(source_class)
        source_bbox = tuple(numeric[3:7])
        placeholder = source_bbox == (0.0, 0.0, 200.0, 200.0)
        x0 = min(max(source_bbox[0], 0.0), float(image_width))
        y0 = min(max(source_bbox[1], 0.0), float(image_height))
        x1 = min(max(source_bbox[2], 0.0), float(image_width))
        y1 = min(max(source_bbox[3], 0.0), float(image_height))
        labels.append(
            V2XLabel(
                target_id=target_id,
                source_class=source_class,
                class_id=class_id,
                class_name=class_name,
                bbox_xyxy=(x0, y0, x1, y1),
                dimensions_hwl=tuple(numeric[7:10]),
                location_camera_xyz=tuple(numeric[10:13]),
                rotation_y=numeric[13],
                is_visible_2d=not placeholder and x1 > x0 and y1 > y0,
                truncated=numeric[0],
                occluded=int(numeric[1]),
                alpha=numeric[2],
            )
        )
    return tuple(labels)


def _parse_calibration_values(path: Path) -> dict[str, np.ndarray]:
    result = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(f"invalid calibration line at {path}:{line_number}")
        key, raw_values = line.split(":", 1)
        try:
            values = np.asarray([float(value) for value in raw_values.split()], dtype=float)
        except ValueError as exc:
            raise ValueError(f"invalid calibration number at {path}:{line_number}") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite calibration value at {path}:{line_number}")
        result[key.strip()] = values
    return result


def _matrix(values: dict[str, np.ndarray], key: str, shape: tuple[int, int]) -> np.ndarray:
    if key not in values:
        raise ValueError(f"calibration is missing {key}")
    if values[key].size != shape[0] * shape[1]:
        raise ValueError(f"calibration {key} must have shape {shape}")
    return values[key].reshape(shape)


def _homogeneous(transform: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=float)
    result[: transform.shape[0], : transform.shape[1]] = transform
    return result


def load_v2x_calibration(path: Path | str) -> V2XCalibration:
    calibration_path = Path(path)
    values = _parse_calibration_values(calibration_path)
    projection = _matrix(values, "P2", (3, 4))
    rectification = _matrix(values, "R0_rect", (3, 3))
    lidar_to_camera = _matrix(values, "Tr_velo_to_cam", (3, 4))
    radar_to_lidar = _matrix(values, "Tr_radar_to_velo", (3, 4))
    radar_to_camera4 = (
        _homogeneous(rectification) @ _homogeneous(lidar_to_camera) @ _homogeneous(radar_to_lidar)
    )
    return V2XCalibration(
        projection,
        rectification,
        lidar_to_camera,
        radar_to_lidar,
        radar_to_camera4[:3],
    )


def iter_v2x_frames(
    source: Path | str, split: str = "val", max_frames: int | None = None
) -> list[V2XFrame]:
    root = Path(source).resolve()
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    split_path = root / "ImageSets" / f"{split}.txt"
    if not split_path.is_file():
        raise FileNotFoundError(f"V2X ImageSet does not exist: {split_path}")
    frame_ids = [line.strip() for line in split_path.read_text().splitlines() if line.strip()]
    seen = set()
    for frame_id in frame_ids:
        if frame_id in seen:
            raise ValueError(f"duplicate frame id in {split_path}: {frame_id}")
        seen.add(frame_id)
    if max_frames is not None:
        frame_ids = frame_ids[:max_frames]
    training = root / "training"
    frames = []
    for frame_id in frame_ids:
        members = {
            "image_1": training / "image_1" / f"{frame_id}.jpg",
            "image_2": training / "image_2" / f"{frame_id}.jpg",
            "image_3": training / "image_3" / f"{frame_id}.jpg",
            "radar": training / "radar" / f"{frame_id}.bin",
            "lidar": training / "velodyne" / f"{frame_id}.bin",
            "calibration": training / "calib" / f"{frame_id}.txt",
            "labels": training / "label_2" / f"{frame_id}.txt",
        }
        for member_name, member_path in members.items():
            if not member_path.is_file():
                raise FileNotFoundError(
                    f"V2X frame {frame_id} is missing {member_name}: {member_path}"
                )
        frames.append(
            V2XFrame(
                scene_id="v2x-radar-i",
                frame_id=frame_id,
                camera_path=members["image_2"],
                auxiliary_camera_paths=(members["image_1"], members["image_3"]),
                radar_path=members["radar"],
                lidar_path=members["lidar"],
                label_path=members["labels"],
                calibration_path=members["calibration"],
                labels=parse_v2x_labels(members["labels"]),
                calibration=load_v2x_calibration(members["calibration"]),
            )
        )
    return frames
