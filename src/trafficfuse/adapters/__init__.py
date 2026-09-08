"""Built-in source dataset adapters."""

from __future__ import annotations

from trafficfuse.adapters.base import DatasetAdapter


def get_adapter(name: str) -> DatasetAdapter:
    normalized = name.lower().replace("_", "-")
    if normalized in {"v2x-radar-i", "v2xradari"}:
        from trafficfuse.adapters.v2x_radar_i import V2XRadarIAdapter

        return V2XRadarIAdapter()
    raise KeyError(f"unknown dataset adapter: {name}")


__all__ = ["DatasetAdapter", "get_adapter"]
