from types import SimpleNamespace

import numpy as np
from PIL import Image

from trafficfuse.fusion.association import Association, AssociationResult
from trafficfuse.fusion.clustering import Cluster, ClusteringResult
from trafficfuse.fusion.visualization import render_fusion_frame


def test_render_distinguishes_dynamic_noise_members_centroid_closest_and_anchor(tmp_path):
    image_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    Image.new("RGB", (100, 80), "white").save(image_path)
    dtype = [("index", "i4"), ("x", "f8"), ("y", "f8"), ("z", "f8")]
    points = np.array(
        [(0, -2.0, -1.0, 10.0), (1, -1.0, -1.0, 10.0), (2, -3.0, -2.0, 10.0)],
        dtype=dtype,
    )
    cluster = Cluster(
        4,
        (0, 1),
        (1.0, 0.0, 10.0),
        (0.0, 0.0, 10.0),
        (-2.0, -1.0, 10.0),
        (1.0, 0.0, 10.0),
        1.0,
        None,
    )
    clustering = ClusteringResult((cluster,), (2,), (0, 1, 2), ())
    associations = AssociationResult(
        (Association(4, 0, None, 0.1, "closest_point", (70.0, 40.0)),),
        (),
        (),
        (),
    )
    calibration = SimpleNamespace(
        radar_to_camera=np.eye(4)[:3],
        projection=np.array(
            [[100.0, 0.0, 50.0, 0.0], [0.0, 100.0, 40.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        ),
    )

    render_fusion_frame(
        image_path,
        output_path,
        [],
        points,
        clustering,
        associations,
        calibration,
    )

    rendered = Image.open(output_path).convert("RGB")
    assert rendered.getpixel((20, 20)) == (83, 216, 251)  # unclustered dynamic point
    assert rendered.getpixel((30, 30)) == (0, 112, 255)  # assigned cluster member
    assert rendered.getpixel((60, 40)) == (255, 0, 255)  # centroid
    assert rendered.getpixel((50, 40)) == (255, 215, 0)  # closest point
    assert rendered.getpixel((75, 40)) == (0, 255, 102)  # actual association anchor ring
