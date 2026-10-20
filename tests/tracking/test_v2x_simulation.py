import numpy as np

from trafficfuse.tracking.v2x_simulation import aggregate_targets


def test_point_aggregation_is_label_free_and_velocity_unknown():
    points = np.array([[0.1, 0.2], [0.3, 0.4], [5.0, 6.0]])
    result = aggregate_targets(points, cell_size=2.0)
    assert len(result) == 2
    assert np.allclose(result[0]["position"], [0.2, 0.3])
    assert result[0]["point_count"] == 2
    assert "velocity" not in result[0]
    assert aggregate_targets(np.empty((0, 2))) == []


def test_simulation_coordinates_require_explicit_marker(tmp_path):
    import json

    import pytest
    from PIL import Image

    from trafficfuse.tracking.data import read_sequence

    Image.new("RGB", (48, 32)).save(tmp_path / "image.png")
    (tmp_path / "frames.jsonl").write_text(
        json.dumps(dict(timestamp=0, image="image.png", radar=[])) + "\n"
    )
    meta = dict(
        sequence_id="s",
        scene_id="s",
        split="train",
        frames="frames.jsonl",
        coordinate_frame="camera_xz_metres",
        timestamp_unit="seconds",
        simulation=True,
    )
    path = tmp_path / "sequence.json"
    path.write_text(json.dumps(meta))
    assert next(iter(read_sequence(path)))[0]["radar"].shape == (1, 0, 8)
    meta["simulation"] = False
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        next(iter(read_sequence(path)))
