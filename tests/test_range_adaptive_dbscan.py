import numpy as np

from trafficfuse.fusion.clustering import ClusteringConfig, range_adaptive_dbscan


def _points(rows):
    dtype = [
        ("index", "i4"),
        ("range", "f8"),
        ("range_rate", "f8"),
        ("rcs", "f8"),
        ("x", "f8"),
        ("y", "f8"),
        ("z", "f8"),
    ]
    return np.array(rows, dtype=dtype)


def test_clustering_filters_static_and_out_of_range_points():
    points = _points(
        [
            (10, 10.0, 1.0, 5.0, 0.0, 0.0, 0.0),
            (11, 10.0, 1.0, 5.0, 0.1, 0.0, 0.0),
            (12, 10.0, 1.0, 5.0, 0.2, 0.0, 0.0),
            (20, 10.0, 0.05, 5.0, 5.0, 5.0, 0.0),
            (21, 120.0, 3.0, 5.0, 6.0, 6.0, 0.0),
        ]
    )

    result = range_adaptive_dbscan(points, ClusteringConfig())

    assert result.filtered_point_indices == (10, 11, 12)
    assert result.rejected_point_indices == (20, 21)
    assert len(result.clusters) == 1
    assert result.clusters[0].point_indices == (10, 11, 12)


def test_clustering_returns_literal_summaries_and_noise():
    points = _points(
        [
            (1, 4.0, -2.0, 4.0, 0.0, 0.0, 0.0),
            (2, 4.1, -1.0, 5.0, 0.2, 0.0, 0.0),
            (3, 4.2, 0.5, 6.0, 0.4, 0.0, 0.0),
            (9, 20.0, 1.0, 3.0, 20.0, 20.0, 1.0),
        ]
    )

    result = range_adaptive_dbscan(points, ClusteringConfig())

    cluster = result.clusters[0]
    assert cluster.cluster_id == 1
    assert cluster.point_indices == (1, 2, 3)
    np.testing.assert_allclose(cluster.centroid_xyz, [0.2, 0.0, 0.0])
    np.testing.assert_allclose(cluster.closest_point_xyz, [0.0, 0.0, 0.0])
    assert cluster.mean_radial_velocity == -2.5 / 3
    assert cluster.mean_rcs == 5.0
    assert result.noise_point_indices == (9,)


def test_clustering_is_deterministic_and_does_not_mutate_input():
    points = _points(
        [
            (1, 5.0, 1.0, 1.0, 0.0, 0.0, 0.0),
            (2, 5.0, 1.0, 1.0, 0.1, 0.0, 0.0),
            (3, 5.0, 1.0, 1.0, 0.2, 0.0, 0.0),
        ]
    )
    before = points.copy()

    first = range_adaptive_dbscan(points, ClusteringConfig())
    second = range_adaptive_dbscan(points, ClusteringConfig())

    assert first == second
    np.testing.assert_array_equal(points, before)


def test_clustering_does_not_merge_points_separated_by_height_or_velocity():
    points = _points(
        [
            (1, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0),
            (2, 10.0, 1.1, 1.0, 0.1, 0.0, 0.0),
            (3, 10.0, 0.9, 1.0, 0.2, 0.0, 0.0),
            (4, 10.0, 4.0, 1.0, 0.0, 0.0, 2.0),
            (5, 10.0, 4.1, 1.0, 0.1, 0.0, 2.0),
            (6, 10.0, 3.9, 1.0, 0.2, 0.0, 2.0),
        ]
    )
    config = ClusteringConfig(
        max_z_difference_m=0.5,
        max_range_rate_difference_mps=0.5,
    )

    result = range_adaptive_dbscan(points, config)

    assert [cluster.point_indices for cluster in result.clusters] == [(1, 2, 3), (4, 5, 6)]


def test_clustering_offsets_control_near_range_connectivity():
    points = _points(
        [
            (1, 5.0, 1.0, 1.0, 0.0, 0.0, 0.0),
            (2, 5.0, 1.0, 1.0, 0.2, 0.0, 0.0),
            (3, 5.0, 1.0, 1.0, 0.4, 0.0, 0.0),
            (4, 5.0, 1.0, 1.0, 1.3, 0.0, 0.0),
            (5, 5.0, 1.0, 1.0, 1.5, 0.0, 0.0),
            (6, 5.0, 1.0, 1.0, 1.7, 0.0, 0.0),
        ]
    )

    result = range_adaptive_dbscan(
        points,
        ClusteringConfig(
            eps_x_base=0.01,
            eps_y_base=0.01,
            eps_x_offset=0.3,
            eps_y_offset=0.3,
        ),
    )

    assert [cluster.point_indices for cluster in result.clusters] == [(1, 2, 3), (4, 5, 6)]
