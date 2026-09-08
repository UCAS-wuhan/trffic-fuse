"""Literal point-set and cross-modal association metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from trafficfuse.fusion.association import Association
from trafficfuse.fusion.clustering import Cluster


@dataclass(frozen=True, slots=True)
class GroundTruthRadarObject:
    det_id: int
    point_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ClusterMatch:
    cluster_id: int
    det_id: int
    iou: float


@dataclass(frozen=True, slots=True)
class MetricResult:
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class ClusterMetricResult(MetricResult):
    mean_best_iou: float
    matches: tuple[ClusterMatch, ...]
    prediction_count: int


def _scores(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def point_set_iou(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 0.0


def evaluate_clusters(
    predicted: list[Cluster] | tuple[Cluster, ...],
    truth: list[GroundTruthRadarObject] | tuple[GroundTruthRadarObject, ...],
    iou_threshold: float = 0.5,
) -> ClusterMetricResult:
    if not 0 <= iou_threshold <= 1:
        raise ValueError("IoU threshold must be between zero and one")
    matrix = np.zeros((len(predicted), len(truth)), dtype=float)
    for row, cluster in enumerate(predicted):
        for column, target in enumerate(truth):
            matrix[row, column] = point_set_iou(cluster.point_indices, target.point_indices)
    best_iou = matrix.max(axis=1) if matrix.shape[1] else np.zeros(len(predicted))
    matches = []
    if matrix.size:
        rows, columns = linear_sum_assignment(-matrix)
        for row, column in zip(rows, columns, strict=True):
            if matrix[row, column] >= iou_threshold:
                matches.append(
                    ClusterMatch(
                        predicted[row].cluster_id,
                        truth[column].det_id,
                        float(matrix[row, column]),
                    )
                )
    tp = len(matches)
    fp = len(predicted) - tp
    fn = len(truth) - tp
    precision, recall, f1 = _scores(tp, fp, fn)
    return ClusterMetricResult(
        tp,
        fp,
        fn,
        precision,
        recall,
        f1,
        float(best_iou.mean()) if len(best_iou) else 0.0,
        tuple(sorted(matches, key=lambda item: item.cluster_id)),
        len(predicted),
    )


def evaluate_associations(
    assignments: list[Association] | tuple[Association, ...],
    cluster_matches: list[ClusterMatch] | tuple[ClusterMatch, ...],
    expected_det_ids: set[int],
    evaluation_det_ids_by_box: dict[int, int] | None = None,
) -> MetricResult:
    truth_by_cluster = {match.cluster_id: match.det_id for match in cluster_matches}

    def evaluation_det_id(assignment: Association) -> int | None:
        if evaluation_det_ids_by_box is not None:
            return evaluation_det_ids_by_box.get(assignment.box_index)
        return assignment.det_id

    correct_det_ids = set()
    for assignment in assignments:
        det_id = evaluation_det_id(assignment)
        if det_id is not None and truth_by_cluster.get(assignment.cluster_id) == det_id:
            correct_det_ids.add(det_id)
    tp = len(correct_det_ids & expected_det_ids)
    fp = len(assignments) - tp
    fn = len(expected_det_ids - correct_det_ids)
    precision, recall, f1 = _scores(tp, fp, fn)
    return MetricResult(tp, fp, fn, precision, recall, f1)
