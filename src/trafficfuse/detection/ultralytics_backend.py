"""Ultralytics YOLO adapter with explicit traffic-class normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from trafficfuse.detection.base import (
    COCO_TRAFFIC_CLASS_MAP,
    ClassMap,
    Detection,
    DetectorConfig,
    DetectorRuntime,
    checkpoint_identity,
    map_detector_class,
    validate_checkpoint,
)


def _as_numpy(value: Any) -> np.ndarray:
    current = value.detach() if hasattr(value, "detach") else value
    current = current.cpu() if hasattr(current, "cpu") else current
    return np.asarray(current.numpy() if hasattr(current, "numpy") else current)


def normalize_ultralytics_result(
    result: Any, class_map: ClassMap = COCO_TRAFFIC_CLASS_MAP
) -> list[Detection]:
    detections, _ = normalize_ultralytics_result_with_stats(result, class_map)
    return detections


def normalize_ultralytics_result_with_stats(
    result: Any, class_map: ClassMap = COCO_TRAFFIC_CLASS_MAP
) -> tuple[list[Detection], int]:
    if result.boxes is None:
        return [], 0
    xyxy = _as_numpy(result.boxes.xyxy)
    classes = _as_numpy(result.boxes.cls).reshape(-1)
    confidences = _as_numpy(result.boxes.conf).reshape(-1)
    if len(xyxy) != len(classes) or len(xyxy) != len(confidences):
        raise ValueError("inconsistent box tensor lengths from Ultralytics")
    detections = []
    filtered = 0
    supported_ids = {detector_id for detector_id, _ in class_map}
    for bbox, class_value, confidence in zip(xyxy, classes, confidences, strict=True):
        detector_class_id = int(class_value)
        try:
            detector_class_name = str(result.names[detector_class_id])
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                f"Ultralytics result has no name for class {detector_class_id}"
            ) from exc
        if detector_class_id not in supported_ids:
            filtered += 1
            continue
        class_id, class_name = map_detector_class(detector_class_id, detector_class_name, class_map)
        detections.append(
            Detection(
                len(detections),
                tuple(float(value) for value in bbox),
                detector_class_id,
                detector_class_name,
                class_id,
                class_name,
                float(confidence),
            )
        )
    return detections, filtered


class UltralyticsDetector:
    def __init__(
        self,
        model_path: Path | str,
        config: DetectorConfig,
        class_map: ClassMap | None = None,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
    ):
        try:
            import torch
            import ultralytics
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics detector dependencies are missing; "
                "install TrafficFuse with the detector extra"
            ) from exc
        checkpoint = Path(model_path).resolve()
        if (expected_size is None) != (expected_sha256 is None):
            raise ValueError("expected_size and expected_sha256 must be supplied together")
        identity = checkpoint_identity(checkpoint)
        if expected_size is not None and expected_sha256 is not None:
            validate_checkpoint(checkpoint, expected_size, expected_sha256)
        device_name = None
        cuda_version = None
        if config.device.lower() != "cpu":
            if not torch.cuda.is_available():
                raise RuntimeError(f"requested CUDA device {config.device} is unavailable")
            try:
                device_index = int(config.device.rsplit(":", 1)[-1])
            except ValueError as exc:
                raise ValueError(
                    f"CUDA device must be an integer index, got {config.device!r}"
                ) from exc
            if device_index >= torch.cuda.device_count():
                raise RuntimeError(f"requested CUDA device {config.device} is unavailable")
            device_name = torch.cuda.get_device_name(device_index)
            cuda_version = torch.version.cuda
        self._torch = torch
        self._model = YOLO(str(checkpoint))
        self._config = config
        self._class_map = class_map or COCO_TRAFFIC_CLASS_MAP
        self._effective_batch_size = config.batch_size
        self.filtered_detector_classes = 0
        self.runtime = DetectorRuntime(
            checkpoint.name,
            identity.sha256,
            config.device,
            ultralytics.__version__,
            torch.__version__,
            cuda_version,
            device_name,
            identity.size,
        )

    def predict(self, image_paths: list[Path]) -> list[list[Detection]]:
        batch_size = self._effective_batch_size
        while True:
            try:
                results = self._model.predict(
                    [str(path) for path in image_paths],
                    imgsz=self._config.image_size,
                    conf=self._config.confidence_threshold,
                    iou=self._config.nms_iou_threshold,
                    device=self._config.device,
                    batch=batch_size,
                    verbose=False,
                )
                self._effective_batch_size = batch_size
                break
            except self._torch.cuda.OutOfMemoryError as exc:
                if batch_size == 1:
                    raise RuntimeError(
                        "CUDA out of memory during detection even with batch size 1"
                    ) from exc
                batch_size = max(1, batch_size // 2)
                self._effective_batch_size = batch_size
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
        if len(results) != len(image_paths):
            raise ValueError(
                f"Ultralytics returned {len(results)} results for {len(image_paths)} images"
            )
        normalized = []
        for result in results:
            detections, filtered = normalize_ultralytics_result_with_stats(
                result, self._class_map
            )
            normalized.append(detections)
            self.filtered_detector_classes = (
                getattr(self, "filtered_detector_classes", 0) + filtered
            )
        return normalized
