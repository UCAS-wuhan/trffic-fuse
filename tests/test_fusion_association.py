import numpy as np

from trafficfuse.fusion.association import (
    VisionBox,
    associate_clusters_to_boxes,
    association_anchor_xyz,
    expand_bbox,
    project_radar_to_image,
    radar_to_device,
)
from trafficfuse.fusion.clustering import Cluster
from trafficfuse.fusion.visualization import vision_box_label


def _cluster(cluster_id, xyz):
    return Cluster(
        cluster_id=cluster_id,
        point_indices=(cluster_id,),
        centroid_xyz=xyz,
        closest_point_xyz=xyz,
        min_xyz=xyz,
        max_xyz=xyz,
        mean_radial_velocity=1.0,
        mean_rcs=5.0,
    )


def test_projection_and_device_axis_mapping_are_hand_derived():
    intrinsics = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    radar_to_camera = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    radar_points = np.array([[2.0, 4.0, 10.0], [1.0, 2.0, -1.0]])

    image = project_radar_to_image(radar_points, radar_to_camera, intrinsics)
    device = radar_to_device(radar_points[:1], radar_to_camera)

    np.testing.assert_allclose(image[0], [70.0, 80.0])
    assert np.isnan(image[1]).all()
    np.testing.assert_allclose(device[0], [2.0, 10.0, -4.0])


def test_bbox_expansion_preserves_center():
    assert expand_bbox((10.0, 20.0, 30.0, 40.0), 1.2) == (8.0, 18.0, 32.0, 42.0)


def test_hungarian_association_is_one_to_one_and_deterministic():
    intrinsics = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    radar_to_camera = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    clusters = [_cluster(1, (0.0, 0.0, 10.0)), _cluster(2, (1.0, 0.0, 10.0))]
    boxes = [
        VisionBox(0, 11, (40.0, 30.0, 60.0, 50.0), 6, "car", "7"),
        VisionBox(1, 12, (55.0, 30.0, 75.0, 50.0), 4, "cyclist", "8"),
    ]

    result = associate_clusters_to_boxes(
        clusters, boxes, radar_to_camera, intrinsics, box_expansion=1.2
    )

    assert [(row.cluster_id, row.box_index, row.det_id) for row in result.assignments] == [
        (1, 0, 11),
        (2, 1, 12),
    ]
    assert result.unmatched_cluster_ids == ()
    assert result.unmatched_box_indices == ()
    assert len(result.candidates) == 3
    assert result.assignments[0].anchor_kind == "centroid"
    assert result.assignments[0].anchor_uv == (50.0, 40.0)


def test_association_retains_explicit_unmatched_objects():
    intrinsics = np.eye(3)
    radar_to_camera = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    result = associate_clusters_to_boxes(
        [_cluster(4, (100.0, 100.0, 1.0))],
        [VisionBox(0, 2, (0.0, 0.0, 10.0, 10.0), 6, "car", None)],
        radar_to_camera,
        intrinsics,
    )

    assert result.assignments == ()
    assert result.unmatched_cluster_ids == (4,)
    assert result.unmatched_box_indices == (0,)


def test_association_uses_closest_point_when_centroid_is_behind_camera():
    intrinsics = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    radar_to_camera = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    )
    cluster = Cluster(
        cluster_id=5,
        point_indices=(0, 1),
        centroid_xyz=(0.0, 0.0, -1.0),
        closest_point_xyz=(0.0, 0.0, 10.0),
        min_xyz=(0.0, 0.0, -1.0),
        max_xyz=(0.0, 0.0, 10.0),
        mean_radial_velocity=1.0,
        mean_rcs=1.0,
    )

    result = associate_clusters_to_boxes(
        [cluster],
        [VisionBox(0, 2, (40.0, 30.0, 60.0, 50.0), 6, "car", None)],
        radar_to_camera,
        intrinsics,
    )

    assert [(item.cluster_id, item.box_index) for item in result.assignments] == [(5, 0)]
    assert np.isfinite(result.assignments[0].cost)
    assert result.assignments[0].anchor_kind == "closest_point"
    assert result.assignments[0].anchor_uv == (50.0, 40.0)
    assert association_anchor_xyz(cluster, result.assignments[0]) == (0.0, 0.0, 10.0)


def test_real_detector_visualization_label_includes_confidence_only_for_predictions():
    prediction = VisionBox(
        0,
        None,
        (0.0, 0.0, 10.0, 10.0),
        3,
        "car",
        None,
        0.91,
        0,
        3,
        "car",
    )
    ground_truth = VisionBox(0, 3, (0.0, 0.0, 10.0, 10.0), 6, "car", "7", 1.0)

    assert vision_box_label(prediction) == "car 0.91"
    assert vision_box_label(ground_truth) == "car"
