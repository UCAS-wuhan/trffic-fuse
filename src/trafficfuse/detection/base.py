"""Detector-neutral prediction types, taxonomy, and model validation."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeAlias

ClassMap: TypeAlias = dict[tuple[int, str], tuple[int, str] | None]

COCO_TRAFFIC_CLASS_MAP: ClassMap = {
    (0, "person"): (4, "pedestrian"),
    (1, "bicycle"): (5, "cyclist"),
    (2, "car"): (0, "car"),
    (3, "motorcycle"): (6, "motorcyclist"),
    (5, "bus"): (2, "bus"),
    (7, "truck"): (1, "truck"),
}


@dataclass(frozen=True, slots=True)
class Detection:
    detection_index: int
    bbox_xyxy: tuple[float, float, float, float]
    detector_class_id: int
    detector_class_name: str
    class_id: int
    class_name: str
    confidence: float

    def __post_init__(self) -> None:
        if self.detection_index < 0:
            raise ValueError("detection_index must be non-negative")
        x0, y0, x1, y1 = self.bbox_xyxy
        if not all(math.isfinite(float(value)) for value in self.bbox_xyxy):
            raise ValueError("bbox values must be finite")
        if x1 <= x0 or y1 <= y0:
            raise ValueError("bbox must have positive area")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be finite and between zero and one")
        if self.detector_class_id < 0 or self.class_id < 0:
            raise ValueError("class ids must be non-negative")
        if not self.detector_class_name or not self.class_name:
            raise ValueError("class names must not be empty")


@dataclass(frozen=True, slots=True)
class DetectionFrame:
    scene_id: str
    frame_id: str
    image_path: Path


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    image_size: int = 640
    confidence_threshold: float = 0.25
    nms_iou_threshold: float = 0.7
    device: str = "0"
    batch_size: int = 16

    def __post_init__(self) -> None:
        if self.image_size < 1:
            raise ValueError("image_size must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between zero and one")
        if not 0 <= self.nms_iou_threshold <= 1:
            raise ValueError("nms_iou_threshold must be between zero and one")


@dataclass(frozen=True, slots=True)
class DetectorRuntime:
    model_name: str
    model_sha256: str
    device: str
    backend_version: str
    torch_version: str | None = None
    cuda_version: str | None = None
    device_name: str | None = None
    model_size: int | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "model_name",
            "model_sha256",
            "device",
            "backend_version",
            "torch_version",
            "cuda_version",
            "device_name",
        ):
            value = getattr(self, field_name)
            if value is not None and type(value) is not str:
                object.__setattr__(self, field_name, str(value))


class VisionDetector(Protocol):
    runtime: DetectorRuntime

    def predict(self, image_paths: Sequence[Path]) -> list[list[Detection]]: ...


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    size: int
    sha256: str


def map_detector_class(
    class_id: int, class_name: str, class_map: ClassMap = COCO_TRAFFIC_CLASS_MAP
) -> tuple[int, str]:
    key = (int(class_id), str(class_name))
    definition = class_map.get(key)
    if definition is not None:
        return definition
    names_for_id = {name for detector_id, name in class_map if detector_id == int(class_id)}
    if not names_for_id:
        raise ValueError(f"unknown detector class id: {class_id}")
    expected = sorted(names_for_id)
    raise ValueError(
        f"detector class name mismatch for id {class_id}: "
        f"expected one of {expected!r}, got {class_name!r}"
    )


def checkpoint_identity(path: Path | str) -> CheckpointIdentity:
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    with checkpoint.open("rb") as stream:
        prefix = stream.read(128)
    if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ValueError(f"checkpoint is a Git LFS pointer, not model data: {checkpoint}")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return CheckpointIdentity(checkpoint.stat().st_size, digest.hexdigest())


def validate_checkpoint(path: Path | str, expected_size: int, expected_sha256: str) -> str:
    identity = checkpoint_identity(path)
    if identity.size != expected_size:
        raise ValueError(f"checkpoint size mismatch: expected {expected_size}, got {identity.size}")
    if identity.sha256.lower() != expected_sha256.lower():
        raise ValueError(
            "checkpoint SHA-256 mismatch: "
            f"expected {expected_sha256.lower()}, got {identity.sha256}"
        )
    return identity.sha256
