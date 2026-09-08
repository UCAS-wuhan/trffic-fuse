from __future__ import annotations

import numpy as np
import pytest

from trafficfuse.v2x.radar import read_v2x_radar


def test_read_v2x_radar_bin_preserves_all_five_source_values(tmp_path):
    path = tmp_path / "000001.bin"
    np.array([[3.0, 4.0, 0.0, 5.0, -2.0]], dtype="<f4").tofile(path)

    points = read_v2x_radar(path)

    assert points.dtype.names == ("index", "x", "y", "z", "range", "range_rate")
    assert points[0]["index"] == 0
    assert points[0]["x"] == pytest.approx(3.0)
    assert points[0]["range_rate"] == pytest.approx(-2.0)


def test_read_v2x_radar_rejects_wrong_point_width(tmp_path):
    path = tmp_path / "bad.bin"
    np.arange(6, dtype="<f4").tofile(path)

    with pytest.raises(ValueError, match="multiple of 5"):
        read_v2x_radar(path)


def test_read_v2x_radar_rejects_inconsistent_range_column(tmp_path):
    path = tmp_path / "bad-range.bin"
    np.array([[3.0, 4.0, 0.0, 50.0, 1.0]], dtype="<f4").tofile(path)

    with pytest.raises(ValueError, match="range column"):
        read_v2x_radar(path)


def test_read_v2x_radar_rejects_non_finite_values(tmp_path):
    path = tmp_path / "nan.bin"
    np.array([[3.0, np.nan, 0.0, 3.0, 1.0]], dtype="<f4").tofile(path)

    with pytest.raises(ValueError, match="non-finite"):
        read_v2x_radar(path)
