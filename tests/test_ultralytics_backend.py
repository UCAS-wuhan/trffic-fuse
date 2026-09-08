from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from trafficfuse.detection.base import COCO_TRAFFIC_CLASS_MAP, DetectorConfig
from trafficfuse.detection.ultralytics_backend import (
    UltralyticsDetector,
    normalize_ultralytics_result,
    normalize_ultralytics_result_with_stats,
)


def _result(class_id=2, class_name="car"):
    names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    names[class_id] = class_name
    return SimpleNamespace(
        names=names,
        boxes=SimpleNamespace(
            xyxy=torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
            cls=torch.tensor([float(class_id)]),
            conf=torch.tensor([0.91]),
        ),
    )


def test_normalize_result_maps_real_tensor_fields():
    rows = normalize_ultralytics_result(_result(), COCO_TRAFFIC_CLASS_MAP)

    assert len(rows) == 1
    assert rows[0].detection_index == 0
    assert rows[0].bbox_xyxy == (10.0, 20.0, 30.0, 40.0)
    assert (rows[0].class_id, rows[0].class_name) == (0, "car")
    assert rows[0].confidence == pytest.approx(0.91)


def test_normalize_result_accepts_empty_boxes():
    result = SimpleNamespace(names={}, boxes=None)

    assert normalize_ultralytics_result(result, COCO_TRAFFIC_CLASS_MAP) == []


def test_normalize_result_rejects_checkpoint_taxonomy_mismatch():
    with pytest.raises(ValueError, match="class name mismatch"):
        normalize_ultralytics_result(_result(class_name="automobile"), COCO_TRAFFIC_CLASS_MAP)


def test_normalize_result_rejects_inconsistent_tensor_lengths():
    result = _result()
    result.boxes.conf = torch.tensor([0.9, 0.8])

    with pytest.raises(ValueError, match="inconsistent box tensor lengths"):
        normalize_ultralytics_result(result, COCO_TRAFFIC_CLASS_MAP)


def test_normalize_result_filters_non_traffic_classes_and_reindexes():
    result = SimpleNamespace(
        names={0: "person", 2: "car", 9: "traffic light"},
        boxes=SimpleNamespace(
            xyxy=torch.tensor(
                [[1.0, 2.0, 11.0, 22.0], [2.0, 3.0, 12.0, 23.0], [3.0, 4.0, 13.0, 24.0]]
            ),
            cls=torch.tensor([9.0, 0.0, 2.0]),
            conf=torch.tensor([0.8, 0.9, 0.7]),
        ),
    )

    rows = normalize_ultralytics_result(result, COCO_TRAFFIC_CLASS_MAP)

    assert [row.class_name for row in rows] == ["pedestrian", "car"]
    assert [row.detection_index for row in rows] == [0, 1]

    _, filtered = normalize_ultralytics_result_with_stats(result, COCO_TRAFFIC_CLASS_MAP)
    assert filtered == 1


def test_detector_retries_cuda_oom_with_progressively_smaller_batches():
    attempted_batches = []

    class FakeModel:
        def predict(self, image_paths, **kwargs):
            attempted_batches.append(kwargs["batch"])
            if kwargs["batch"] > 2:
                raise torch.cuda.OutOfMemoryError("synthetic OOM")
            return [SimpleNamespace(names={}, boxes=None) for _ in image_paths]

    detector = UltralyticsDetector.__new__(UltralyticsDetector)
    detector._torch = torch
    detector._model = FakeModel()
    detector._config = DetectorConfig(device="0", batch_size=8)
    detector._class_map = COCO_TRAFFIC_CLASS_MAP
    detector._effective_batch_size = 8

    rows = detector.predict([Path("a.jpg"), Path("b.jpg")])

    assert rows == [[], []]
    assert attempted_batches == [8, 4, 2]
    assert detector._effective_batch_size == 2
