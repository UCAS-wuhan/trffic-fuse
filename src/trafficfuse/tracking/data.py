"""Strict standardized sequence reader; vendor mappings must be supplied upstream."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def read_sequence(manifest, device="cpu"):
    path = Path(manifest)
    meta = json.loads(path.read_text())
    coordinate_ok = meta["coordinate_frame"] == "road_metres" or (
        meta["coordinate_frame"] == "camera_xz_metres" and meta.get("simulation") is True
    )
    if not coordinate_ok or meta["timestamp_unit"] != "seconds":
        raise ValueError("explicit road_metres coordinates and seconds are required")
    if meta["split"] not in ("train", "val", "test") or not meta["scene_id"]:
        raise ValueError("sequence must declare scene and split")
    previous = None
    with (path.parent / meta["frames"]).open() as stream:
        for line in stream:
            record = json.loads(line)
            timestamp = float(record["timestamp"])
            if not math.isfinite(timestamp) or previous is not None and timestamp <= previous:
                raise ValueError("non-finite or non-increasing sequence timestamp")
            with Image.open(path.parent / record["image"]) as image:
                image = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255
            rows = []
            for target in record["radar"]:
                position = target.get("position", [float("nan")] * 2)
                velocity = target.get("velocity", [float("nan")] * 2)
                extent = target.get("rectangle_extent", [float("nan")] * 2)
                count = target.get("point_count")
                if count is not None and count < 0:
                    raise ValueError("negative point count")
                rows.append(
                    [
                        *position,
                        *velocity,
                        *extent,
                        math.log1p(count) if count is not None else float("nan"),
                        target.get("age_seconds", float("nan")),
                    ]
                )
            radar = torch.tensor(rows, dtype=torch.float32).reshape(1, -1, 8)
            frame = dict(
                images=torch.from_numpy(image).permute(2, 0, 1)[None].to(device),
                radar=radar.to(device),
                radar_mask=torch.ones(1, len(rows), dtype=torch.bool, device=device),
                delta_t=torch.tensor(
                    [0 if previous is None else timestamp - previous], device=device
                ),
                timestamp=timestamp,
                sequence_id=meta["sequence_id"],
            )
            if "road_to_normalized_image" in meta:
                matrix = torch.tensor(
                    meta["road_to_normalized_image"], dtype=torch.float32, device=device
                )
                if matrix.shape != (3, 3) or not torch.isfinite(matrix).all():
                    raise ValueError("invalid road-plane homography")
                frame["homography"] = matrix[None]
            gt = record.get("labels", dict(targets=[], complete=False))
            ids = [t["id"] for t in gt["targets"]]
            if len(set(ids)) != len(ids):
                raise ValueError("duplicate ground-truth identity")
            previous = timestamp
            yield frame, gt


def validate_splits(manifests):
    scenes = {}
    for manifest in manifests:
        meta = json.loads(Path(manifest).read_text())
        if meta["scene_id"] in scenes and scenes[meta["scene_id"]] != meta["split"]:
            raise ValueError("scene leaks across train/validation/test splits")
        scenes[meta["scene_id"]] = meta["split"]
