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
from trafficfuse.fusion.clustering import ClusteringResult


def vision_box_label(box: VisionBox) -> str:
    if box.detector_class_id is not None and box.confidence is not None:
        return f"{box.class_name} {box.confidence:.2f}"
    return box.class_name


def render_fusion_frame(
    image_path: Path | str,
    output_path: Path | str,
    boxes: list[VisionBox],
    radar_points: np.ndarray,
    clustering: ClusteringResult,
    associations: AssociationResult,
    calibration: Any,
) -> Path:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    assigned_boxes = {item.box_index for item in associations.assignments}
    assignments_by_cluster = {item.cluster_id: item for item in associations.assignments}
    for box in boxes:
        color = "#00b050" if box.box_index in assigned_boxes else "#ff8c00"
        draw.rectangle(box.bbox_xyxy, outline=color, width=3)
        draw.text(
            (box.bbox_xyxy[0], max(0, box.bbox_xyxy[1] - 14)),
            vision_box_label(box),
            fill=color,
        )
    projection = (
        calibration.camera_intrinsics
        if hasattr(calibration, "camera_intrinsics")
        else calibration.projection
    )
    point_positions = {
        int(point_id): position for position, point_id in enumerate(radar_points["index"])
    }
    filtered_positions = [
        point_positions[point_id]
        for point_id in clustering.filtered_point_indices
        if point_id in point_positions
    ]
    projected_points = np.empty((0, 2), dtype=float)
    projected_by_id: dict[int, np.ndarray] = {}
    if filtered_positions:
        xyz = np.column_stack(
            [radar_points[name][filtered_positions] for name in ("x", "y", "z")]
        )
        projected_points = project_radar_to_image(
            xyz, calibration.radar_to_camera, projection
        )
        projected_by_id = dict(
            zip(clustering.filtered_point_indices, projected_points, strict=True)
        )
    cluster_by_point = {
        point_id: cluster.cluster_id
        for cluster in clustering.clusters
        for point_id in cluster.point_indices
    }
    for point_id, uv in projected_by_id.items():
        if not np.isfinite(uv).all():
            continue
        cluster_id = cluster_by_point.get(point_id)
        if cluster_id is None:
            color, radius = "#53d8fb", 1
        elif cluster_id in assignments_by_cluster:
            color, radius = "#0070ff", 2
        else:
            color, radius = "#cc0000", 2
        x, y = (float(value) for value in uv)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    if clustering.clusters:
        centroid_uv = project_radar_to_image(
            np.asarray([cluster.centroid_xyz for cluster in clustering.clusters]),
            calibration.radar_to_camera,
            projection,
        )
        closest_uv = project_radar_to_image(
            np.asarray([cluster.closest_point_xyz for cluster in clustering.clusters]),
            calibration.radar_to_camera,
            projection,
        )
        for _cluster, centroid, closest in zip(
            clustering.clusters, centroid_uv, closest_uv, strict=True
        ):
            if np.isfinite(centroid).all():
                x, y = (float(value) for value in centroid)
                draw.line((x - 4, y, x + 4, y), fill="#ff00ff", width=2)
                draw.line((x, y - 4, x, y + 4), fill="#ff00ff", width=2)
            if np.isfinite(closest).all():
                x, y = (float(value) for value in closest)
                draw.rectangle((x - 3, y - 3, x + 3, y + 3), fill="#ffd700")
    boxes_by_index = {box.box_index: box for box in boxes}
    for assignment in associations.assignments:
        x, y = assignment.anchor_uv
        if not np.isfinite((x, y)).all():
            continue
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="#00ff66", width=2)
        box = boxes_by_index.get(assignment.box_index)
        if box is not None:
            x0, y0, x1, y1 = box.bbox_xyxy
            draw.line((x, y, (x0 + x1) / 2, (y0 + y1) / 2), fill="#00ff66", width=1)
    if image.width >= 400:
        legend = "cyan=noise blue/red=members magenta=centroid yellow=closest green=anchor"
        draw.rectangle((4, image.height - 22, 690, image.height - 3), fill="#000000")
        draw.text((8, image.height - 20), legend, fill="#ffffff")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    return destination
