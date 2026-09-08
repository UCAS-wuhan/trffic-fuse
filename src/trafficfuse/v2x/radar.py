"""Read the released V2X-Radar-I N x 5 radar point files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

RADAR_DTYPE = np.dtype(
    [
        ("index", "<i8"),
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("range", "<f4"),
        ("range_rate", "<f4"),
    ]
)


def validate_v2x_radar_layout(points: np.ndarray) -> None:
    """Reject corrupt data or an incompatible release layout."""
    names = points.dtype.names or ()
    required = ("x", "y", "z", "range", "range_rate")
    if any(name not in names for name in required):
        raise ValueError(f"radar points do not contain the expected fields: {required}")
    values = np.column_stack([points[name] for name in required])
    if not np.isfinite(values).all():
        raise ValueError("radar BIN contains non-finite values")
    coordinate_range = np.linalg.norm(values[:, :3].astype(np.float64), axis=1)
    if not np.allclose(coordinate_range, values[:, 3], rtol=0.02, atol=0.25):
        raise ValueError("radar range column is inconsistent with x/y/z")


def read_v2x_radar(path: Path | str) -> np.ndarray:
    """Load one little-endian float32 ``x,y,z,range,radial_velocity`` frame."""
    radar_path = Path(path)
    values = np.fromfile(radar_path, dtype="<f4")
    if values.size == 0 or values.size % 5:
        raise ValueError(f"radar BIN float count must be a non-zero multiple of 5: {radar_path}")
    matrix = values.reshape(-1, 5)
    points = np.empty(len(matrix), dtype=RADAR_DTYPE)
    points["index"] = np.arange(len(matrix), dtype=np.int64)
    for name, column in zip(("x", "y", "z", "range", "range_rate"), matrix.T, strict=True):
        points[name] = column
    validate_v2x_radar_layout(points)
    return points
