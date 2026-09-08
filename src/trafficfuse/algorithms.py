"""Interfaces presented to clustering, detection, association and fusion experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class FrameBundle:
    scene_id: str
    device_id: str
    frame_id: str
    camera_timestamp_ns: int
    sync_status: str = "matched"
    coordinate_frame: str = "camera_device"
    image_ref: str | None = None
    radar_points: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    allow_unready: bool = False

    def __post_init__(self) -> None:
        if not self.allow_unready and self.sync_status != "matched":
            raise ValueError("algorithm input must be synchronized")
        if not self.allow_unready and self.coordinate_frame != "camera_device":
            raise ValueError("algorithm input must use camera_device coordinates")


class RadarClusterer(Protocol):
    def cluster(self, bundle: FrameBundle) -> list[dict[str, Any]]: ...


class VisionDetector(Protocol):
    def detect(self, bundle: FrameBundle) -> list[dict[str, Any]]: ...


class Associator(Protocol):
    def associate(
        self, bundle: FrameBundle, radar: list[dict[str, Any]], vision: list[dict[str, Any]]
    ) -> list[dict[str, Any]]: ...


class Tracker(Protocol):
    def update(
        self, bundle: FrameBundle, targets: list[dict[str, Any]]
    ) -> list[dict[str, Any]]: ...


class FusionAlgorithm(Protocol):
    def process(self, bundle: FrameBundle) -> list[dict[str, Any]]: ...
