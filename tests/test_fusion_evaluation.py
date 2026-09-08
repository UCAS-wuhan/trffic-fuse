from trafficfuse.fusion.association import Association
from trafficfuse.fusion.clustering import Cluster
from trafficfuse.fusion.evaluation import (
    GroundTruthRadarObject,
    evaluate_associations,
    evaluate_clusters,
)


def _cluster(cluster_id, indices):
    return Cluster(
        cluster_id,
        tuple(indices),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
        0.0,
        None,
    )


def test_cluster_metrics_use_point_set_iou_and_literal_counts():
    predicted = [_cluster(1, [1, 2, 3]), _cluster(2, [5]), _cluster(3, [9])]
    truth = [GroundTruthRadarObject(10, (1, 2, 3)), GroundTruthRadarObject(20, (5, 6))]

    result = evaluate_clusters(predicted, truth, iou_threshold=0.5)

    assert (result.true_positive, result.false_positive, result.false_negative) == (2, 1, 0)
    assert result.precision == 2 / 3
    assert result.recall == 1.0
    assert result.f1 == 0.8
    assert result.mean_best_iou == 0.5
    assert [(row.cluster_id, row.det_id, row.iou) for row in result.matches] == [
        (1, 10, 1.0),
        (2, 20, 0.5),
    ]


def test_association_metrics_count_wrong_pair_as_fp_and_fn():
    cluster_result = evaluate_clusters(
        [_cluster(1, [1, 2]), _cluster(2, [5, 6])],
        [GroundTruthRadarObject(10, (1, 2)), GroundTruthRadarObject(20, (5, 6))],
    )
    assignments = [Association(1, 0, 10, 0.0), Association(2, 1, 99, 0.0)]

    result = evaluate_associations(assignments, cluster_result.matches, {10, 20})

    assert (result.true_positive, result.false_positive, result.false_negative) == (1, 1, 1)
    assert result.precision == 0.5
    assert result.recall == 0.5
    assert result.f1 == 0.5
