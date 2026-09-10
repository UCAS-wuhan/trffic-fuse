"""Deterministic range-adaptive elliptical DBSCAN for sparse roadside radar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ClusteringConfig:
    eps_x_base: float = 0.1
    eps_y_base: float = 0.25
    eps_x_offset: float = 1.5
    eps_y_offset: float = 1.5
    max_z_difference_m: float | None = None
    max_range_rate_difference_mps: float | None = None
    min_neighbors: int = 2
    max_range_m: float = 100.0
    min_abs_range_rate_mps: float = 0.1

    def __post_init__(self) -> None:
        if self.eps_x_base < 0 or self.eps_y_base < 0:
            raise ValueError("adaptive epsilon slopes cannot be negative")
        if self.eps_x_offset <= 0 or self.eps_y_offset <= 0:
            raise ValueError("adaptive epsilon offsets must be positive")
        if self.max_z_difference_m is not None and self.max_z_difference_m <= 0:
            raise ValueError("maximum Z difference must be positive")
        if (
            self.max_range_rate_difference_mps is not None
            and self.max_range_rate_difference_mps <= 0
        ):
            raise ValueError("maximum range-rate difference must be positive")
        if self.min_neighbors < 1:
            raise ValueError("min_neighbors must be at least one")
        if self.max_range_m <= 0 or self.min_abs_range_rate_mps < 0:
            raise ValueError("range filters must be non-negative and max range positive")


@dataclass(frozen=True, slots=True)
class Cluster:
    cluster_id: int
    point_indices: tuple[int, ...]
    centroid_xyz: tuple[float, float, float]
    closest_point_xyz: tuple[float, float, float]
    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]
    mean_radial_velocity: float
    mean_rcs: float | None


@dataclass(frozen=True, slots=True)
class ClusteringResult:
    clusters: tuple[Cluster, ...]
    noise_point_indices: tuple[int, ...]
    filtered_point_indices: tuple[int, ...]
    rejected_point_indices: tuple[int, ...]


_REQUIRED_FIELDS = {"index", "range", "range_rate", "x", "y", "z"}


def _validate_points(points: np.ndarray) -> None:
    names = set(points.dtype.names or ())
    missing = sorted(_REQUIRED_FIELDS - names)
    if missing:
        raise ValueError(f"radar points missing required fields: {missing}")


def range_adaptive_dbscan(
    points: np.ndarray, config: ClusteringConfig | None = None
) -> ClusteringResult:
    """Cluster moving radar returns with a range-adaptive elliptical neighborhood."""
    config = config or ClusteringConfig()
    _validate_points(points)
    ranges = np.asarray(points["range"], dtype=float)
    rates = np.asarray(points["range_rate"], dtype=float)
    valid = (
        np.isfinite(ranges)
        & np.isfinite(rates)
        & (ranges >= 0)
        & (ranges < config.max_range_m)
        & (np.abs(rates) > config.min_abs_range_rate_mps)
    )
    filtered = points[valid].copy()
    source_indices = tuple(int(value) for value in filtered["index"])
    rejected_indices = tuple(int(value) for value in points["index"][~valid])
    if len(filtered) == 0:
        return ClusteringResult((), (), (), rejected_indices)

    xy = np.column_stack((filtered["x"], filtered["y"])).astype(float)
    z = np.asarray(filtered["z"], dtype=float)
    range_rate = np.asarray(filtered["range_rate"], dtype=float)
    labels = np.zeros(len(filtered), dtype=int)

    def neighbors(point_index: int) -> list[int]:
        radius = max(float(filtered["range"][point_index]), 0.0)
        eps_x = config.eps_x_offset + config.eps_x_base * np.sqrt(radius)
        eps_y = config.eps_y_offset + config.eps_y_base * np.sqrt(radius)
        differences = xy - xy[point_index]
        distance_squared = (differences[:, 0] / eps_x) ** 2 + (differences[:, 1] / eps_y) ** 2
        eligible = distance_squared < 1.0
        if config.max_z_difference_m is not None:
            eligible &= np.abs(z - z[point_index]) <= config.max_z_difference_m
        if config.max_range_rate_difference_mps is not None:
            eligible &= (
                np.abs(range_rate - range_rate[point_index])
                <= config.max_range_rate_difference_mps
            )
        return [
            index
            for index in np.flatnonzero(eligible).tolist()
            if index != point_index
        ]

    cluster_number = 0
    for seed in range(len(filtered)):
        if labels[seed] != 0:
            continue
        seed_neighbors = neighbors(seed)
        if len(seed_neighbors) < config.min_neighbors:
            labels[seed] = -1
            continue
        cluster_number += 1
        labels[seed] = cluster_number
        queue = list(seed_neighbors)
        queued = set(seed_neighbors)
        cursor = 0
        while cursor < len(queue):
            candidate = queue[cursor]
            cursor += 1
            if labels[candidate] == -1:
                labels[candidate] = cluster_number
            if labels[candidate] != 0:
                continue
            labels[candidate] = cluster_number
            candidate_neighbors = neighbors(candidate)
            if len(candidate_neighbors) >= config.min_neighbors:
                for neighbor in candidate_neighbors:
                    if neighbor not in queued:
                        queue.append(neighbor)
                        queued.add(neighbor)

    clusters = []
    for cluster_id in range(1, cluster_number + 1):
        members = filtered[labels == cluster_id]
        xyz = np.column_stack((members["x"], members["y"], members["z"])).astype(float)
        closest = int(np.argmin(np.asarray(members["range"], dtype=float)))
        names = set(members.dtype.names or ())
        mean_rcs = float(np.mean(members["rcs"])) if "rcs" in names else None
        clusters.append(
            Cluster(
                cluster_id=cluster_id,
                point_indices=tuple(int(value) for value in members["index"]),
                centroid_xyz=tuple(float(value) for value in xyz.mean(axis=0)),
                closest_point_xyz=tuple(float(value) for value in xyz[closest]),
                min_xyz=tuple(float(value) for value in xyz.min(axis=0)),
                max_xyz=tuple(float(value) for value in xyz.max(axis=0)),
                mean_radial_velocity=float(np.mean(members["range_rate"])),
                mean_rcs=mean_rcs,
            )
        )
    noise = tuple(int(value) for value in filtered["index"][labels == -1])
    return ClusteringResult(tuple(clusters), noise, source_indices, rejected_indices)
