"""Headless diagnostic rendering for projected target-level fusion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from trafficfuse.fusion.association import (
    AssociationResult,
    VisionBox,
    project_radar_to_image,
)
from trafficfuse.fusion.clustering import Cluster


def vision_box_label(box: VisionBox) -> str:
    if box.detector_class_id is not None and box.confidence is not None:
        return f"{box.class_name} {box.confidence:.2f}"
    return box.class_name


def render_fusion_frame(
    image_path: Path | str,
    output_path: Path | str,
    boxes: list[VisionBox],
    clusters: tuple[Cluster, ...],
    associations: AssociationResult,
    calibration: Any,
) -> Path:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    assigned_boxes = {item.box_index for item in associations.assignments}
    assigned_clusters = {item.cluster_id for item in associations.assignments}
    for box in boxes:
        color = "#00b050" if box.box_index in assigned_boxes else "#ff8c00"
        draw.rectangle(box.bbox_xyxy, outline=color, width=3)
        draw.text(
            (box.bbox_xyxy[0], max(0, box.bbox_xyxy[1] - 14)),
            vision_box_label(box),
            fill=color,
        )
    if clusters:
        projected = project_radar_to_image(
            np.asarray([cluster.centroid_xyz for cluster in clusters]),
            calibration.radar_to_camera,
            getattr(calibration, "camera_intrinsics", calibration.projection),
        )
        for cluster, uv in zip(clusters, projected, strict=True):
            if not np.isfinite(uv).all():
                continue
            color = "#0070ff" if cluster.cluster_id in assigned_clusters else "#cc0000"
            x, y = (float(value) for value in uv)
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    return destination
