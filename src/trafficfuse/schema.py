"""Canonical in-memory records shared by dataset adapters and algorithms."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CoordinateFrame(str, Enum):
    """Coordinate frames that may appear before and after normalization."""

    CAMERA_DEVICE = "camera_device"
    SOURCE_LOCAL_ENU = "source_local_enu"
    SENSOR_NATIVE = "sensor_native"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class FrameRecord:
    scene_id: str
    device_id: str
    frame_id: str
    camera_timestamp_ns: int | None = None
    camera_path: str | None = None
    radar_timestamp_ns: int | None = None
    radar_time_offset_ns: int | None = None
    radar_points_ref: str | None = None
    radar_tensor_ref: str | None = None
    sync_status: str = "missing_radar"
    calibration_id: str | None = None
    source_dataset: str | None = None
    source_frame_id: str | None = None
    quality_flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TargetRecord:
    scene_id: str
    device_id: str
    frame_id: str
    timestamp_ns: int | None
    object_id: str
    track_id: str | None
    class_id: int
    class_name: str
    source: str
    coordinate_frame: CoordinateFrame
    class_confidence: float | None = None
    x: float | None = None
    y: float | None = None
    z: float | None = None
    length: float | None = None
    width: float | None = None
    height: float | None = None
    yaw: float | None = None
    vx: float | None = None
    vy: float | None = None
    vz: float | None = None
    radial_velocity: float | None = None
    detection_confidence: float | None = None
    tracking_confidence: float | None = None
    source_sensor_ids: list[str] = field(default_factory=list)
    source_object_ids: list[str] = field(default_factory=list)
    source_class: str | None = None
    source_class_id: str | int | None = None
    source_track_id: str | None = None
    source_attributes: dict[str, Any] = field(default_factory=dict)
    is_interpolated: bool = False
    is_pseudo_label: bool = False
    quality_flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RadarPointRecord:
    scene_id: str
    sensor_id: str
    frame_id: str
    timestamp_ns: int | None
    point_index: int
    coordinate_frame: CoordinateFrame
    x: float | None = None
    y: float | None = None
    z: float | None = None
    range: float | None = None
    azimuth: float | None = None
    elevation: float | None = None
    radial_velocity: float | None = None
    rcs: float | None = None
    snr: float | None = None
    magnitude: float | None = None
    timestamp_offset_ns: int | None = None
    source_attributes: dict[str, Any] = field(default_factory=dict)
    quality_flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RadarClusterRecord:
    scene_id: str
    device_id: str
    frame_id: str
    timestamp_ns: int | None
    cluster_id: str
    point_indices: list[int]
    num_points: int
    coordinate_frame: CoordinateFrame
    centroid_x: float | None = None
    centroid_y: float | None = None
    centroid_z: float | None = None
    min_x: float | None = None
    min_y: float | None = None
    min_z: float | None = None
    max_x: float | None = None
    max_y: float | None = None
    max_z: float | None = None
    mean_radial_velocity: float | None = None
    velocity_std: float | None = None
    mean_rcs: float | None = None
    mean_snr: float | None = None
    cluster_confidence: float | None = None
    algorithm: str = "source_instance"
    algorithm_version: str | None = None
    parameters_hash: str | None = None
    quality_flags: list[str] = field(default_factory=list)
