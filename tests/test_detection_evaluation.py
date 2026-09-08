import pytest

from trafficfuse.detection.base import Detection
from trafficfuse.detection.evaluation import CameraTruth, bbox_iou, evaluate_detections


def _detection(index, bbox, detector_class_id, detector_name, canonical_id, canonical_name):
    return Detection(
        index,
        bbox,
        detector_class_id,
        detector_name,
        canonical_id,
        canonical_name,
        0.9,
    )


def test_bbox_iou_is_hand_derived():
    assert bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_evaluation_is_class_aware_and_excludes_group():
    predicted = [
        _detection(0, (0, 0, 10, 10), 3, "car", 0, "car"),
        _detection(1, (20, 20, 30, 30), 3, "car", 0, "car"),
    ]
    truth = [
        CameraTruth(10, (0, 0, 10, 10), 6, 0, "car"),
        CameraTruth(11, (20, 20, 30, 30), 4, 5, "cyclist"),
        CameraTruth(12, (40, 40, 50, 50), 3, None, "group"),
    ]

    result = evaluate_detections(predicted, truth, iou_threshold=0.5)

    assert (result.true_positive, result.false_positive, result.false_negative) == (1, 1, 1)
    assert result.unsupported_truth == 1
    assert result.prediction_count == 2
    assert result.supported_truth_count == 2
    assert result.mean_matched_iou == 1.0
    assert [(match.detection_index, match.det_id) for match in result.matches] == [(0, 10)]


def test_evaluation_enforces_one_to_one_matches():
    predicted = [
        _detection(0, (0, 0, 10, 10), 3, "car", 0, "car"),
        _detection(1, (0, 0, 9, 9), 3, "car", 0, "car"),
    ]
    truth = [CameraTruth(10, (0, 0, 10, 10), 6, 0, "car")]

    result = evaluate_detections(predicted, truth)

    assert result.true_positive == 1
    assert result.false_positive == 1
    assert result.false_negative == 0
    assert result.matches == (result.matches[0],)
    assert result.matches[0].detection_index == 0


def test_evaluation_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="IoU threshold"):
        evaluate_detections([], [], 1.1)
