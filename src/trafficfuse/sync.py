"""Timestamp normalization and deterministic nearest-frame association."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True, slots=True)
class TimestampMatch:
    camera_index: int
    radar_index: int | None
    offset_ns: int | None
    status: str


def timestamp_to_ns(value: int | float, unit: str = "auto") -> int:
    """Normalize seconds, milliseconds, microseconds, or nanoseconds to nanoseconds."""
    if unit == "auto":
        magnitude = abs(int(value)) if isinstance(value, Integral) else abs(float(value))
        if magnitude < 1e11:
            unit = "s"
        elif magnitude < 1e14:
            unit = "ms"
        elif magnitude < 1e17:
            unit = "us"
        else:
            unit = "ns"
    factors = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}
    if unit not in factors:
        raise ValueError(f"unsupported timestamp unit: {unit}")
    if isinstance(value, Integral):
        return int(value) * factors[unit]
    return int(round(float(value) * factors[unit]))


def nearest_timestamp_matches(
    camera_ns: Iterable[int], radar_ns: Iterable[int], tolerance_ns: int = 50_000_000
) -> list[TimestampMatch]:
    """Match each camera timestamp to the nearest radar timestamp."""
    cameras = np.asarray(list(camera_ns), dtype=np.int64)
    radars = np.asarray(list(radar_ns), dtype=np.int64)
    if radars.size == 0:
        return [TimestampMatch(i, None, None, "missing_radar") for i in range(len(cameras))]

    order = np.argsort(radars, kind="stable")
    sorted_radars = radars[order]
    matches: list[TimestampMatch] = []
    for camera_index, camera_time in enumerate(cameras):
        insertion = int(np.searchsorted(sorted_radars, camera_time, side="left"))
        candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(sorted_radars)]
        sorted_index = min(candidates, key=lambda i: (abs(int(sorted_radars[i] - camera_time)), i))
        radar_index = int(order[sorted_index])
        offset = int(radars[radar_index] - camera_time)
        status = "matched" if abs(offset) <= tolerance_ns else "out_of_tolerance"
        matches.append(TimestampMatch(camera_index, radar_index, offset, status))
    return matches
