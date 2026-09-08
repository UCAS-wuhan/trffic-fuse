"""Coordinate transformation helpers."""

from __future__ import annotations

import numpy as np


def validate_transform(transform_4x4: np.ndarray) -> np.ndarray:
    """Validate and return a floating-point homogeneous rigid transform."""
    transform = np.asarray(transform_4x4, dtype=float)
    if transform.shape != (4, 4):
        raise ValueError("transform must have shape (4, 4)")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("transform last row must be [0, 0, 0, 1]")
    rotation = transform[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5):
        raise ValueError("transform rotation must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError("transform rotation determinant must equal 1")
    return transform


def transform_points(points_xyz: np.ndarray, transform_4x4: np.ndarray) -> np.ndarray:
    """Apply a homogeneous transform to an N by 3 point array."""
    transform = validate_transform(transform_4x4)
    points = np.asarray(points_xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    homogeneous = np.column_stack([points, np.ones(len(points), dtype=float)])
    return (homogeneous @ transform.T)[:, :3]


def transform_vectors(vectors_xyz: np.ndarray, transform_4x4: np.ndarray) -> np.ndarray:
    """Rotate vectors without applying translation."""
    transform = validate_transform(transform_4x4)
    vectors = np.asarray(vectors_xyz, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError("vectors must have shape (N, 3)")
    return vectors @ transform[:3, :3].T
