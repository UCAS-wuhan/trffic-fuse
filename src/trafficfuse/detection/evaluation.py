"""Class-aware one-to-one evaluation for camera detections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from trafficfuse.detection.base import Detection


@dataclass(frozen=True, slots=True)
class CameraTruth:
    det_id: int
    bbox_xyxy: tuple[float, float, float, float]
    source_category_id: int
    class_id: int | None
    class_name: str


@dataclass(frozen=True, slots=True)
class DetectionMatch:
    detection_index: int
    det_id: int
    iou: float


@dataclass(frozen=True, slots=True)
class DetectionMetricResult:
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float
    mean_matched_iou: float
    matches: tuple[DetectionMatch, ...]
    prediction_count: int
    supported_truth_count: int
    unsupported_truth: int


def bbox_iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    left_x0, left_y0, left_x1, left_y1 = (float(value) for value in left)
    right_x0, right_y0, right_x1, right_y1 = (float(value) for value in right)
    intersection_width = max(0.0, min(left_x1, right_x1) - max(left_x0, right_x0))
    intersection_height = max(0.0, min(left_y1, right_y1) - max(left_y0, right_y0))
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left_x1 - left_x0) * max(0.0, left_y1 - left_y0)
    right_area = max(0.0, right_x1 - right_x0) * max(0.0, right_y1 - right_y0)
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def evaluate_detections(
    predicted: list[Detection] | tuple[Detection, ...],
    truth: list[CameraTruth] | tuple[CameraTruth, ...],
    iou_threshold: float = 0.5,
) -> DetectionMetricResult:
    if not 0 <= iou_threshold <= 1:
        raise ValueError("IoU threshold must be between zero and one")
    supported = [target for target in truth if target.class_id is not None]
    unsupported_count = len(truth) - len(supported)
    matrix = np.zeros((len(predicted), len(supported)), dtype=float)
    for row, detection in enumerate(predicted):
        for column, target in enumerate(supported):
            if detection.class_id == target.class_id:
                matrix[row, column] = bbox_iou(detection.bbox_xyxy, target.bbox_xyxy)
    matches = []
    if matrix.size:
        rows, columns = linear_sum_assignment(-matrix)
        for row, column in zip(rows, columns, strict=True):
            if matrix[row, column] >= iou_threshold:
                matches.append(
                    DetectionMatch(
                        predicted[row].detection_index,
                        supported[column].det_id,
                        float(matrix[row, column]),
                    )
                )
    matches.sort(key=lambda item: item.detection_index)
    true_positive = len(matches)
    false_positive = len(predicted) - true_positive
    false_negative = len(supported) - true_positive
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return DetectionMetricResult(
        true_positive,
        false_positive,
        false_negative,
        precision,
        recall,
        f1,
        sum(match.iou for match in matches) / len(matches) if matches else 0.0,
        tuple(matches),
        len(predicted),
        len(supported),
        unsupported_count,
    )
