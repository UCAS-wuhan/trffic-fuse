"""Normalize the released V2X-Radar-I KITTI-like layout."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from trafficfuse.adapters.base import ConversionOptions, InspectionResult
from trafficfuse.reporting import ValidationReport
from trafficfuse.storage import (
    CanonicalDatasetWriter,
    write_records_parquet,
    write_records_parquet_stream,
)
from trafficfuse.v2x.frames import (
    V2XFrame,
    iter_v2x_frames,
    load_v2x_calibration,
    parse_v2x_labels,
)
from trafficfuse.v2x.frames import (
    map_v2x_class as _map_v2x_class,
)
from trafficfuse.v2x.radar import read_v2x_radar


def map_v2x_class(source_class: str) -> tuple[int, str]:
    class_id, class_name = _map_v2x_class(source_class)
    return (8 if class_id is None else class_id, class_name)


def parse_kitti_label_file(path: Path | str) -> list[dict[str, Any]]:
    """Compatibility wrapper around the strict V2X extended-label reader."""
    return [
        {
            "source_class": label.source_class,
            "truncated": label.truncated,
            "occluded": label.occluded,
            "alpha": label.alpha,
            "bbox_xyxy": list(label.bbox_xyxy),
            "dimensions_hwl": list(label.dimensions_hwl),
            "location_camera_xyz": list(label.location_camera_xyz),
            "rotation_y": label.rotation_y,
            "score": label.score,
            "target_id": label.target_id,
        }
        for label in parse_v2x_labels(path)
    ]


def parse_calibration_file(path: Path | str) -> dict[str, list[list[float]]]:
    """Compatibility representation of the calibrated transforms."""
    calibration = load_v2x_calibration(path)
    return {
        "P2": calibration.projection.tolist(),
        "R0_rect": calibration.rectification.tolist(),
        "Tr_velo_to_cam": calibration.lidar_to_camera.tolist(),
        "Tr_radar_to_velo": calibration.radar_to_lidar.tolist(),
        "Tr_radar_to_cam": calibration.radar_to_camera.tolist(),
    }


def _conversion_frames(root: Path) -> list[V2XFrame]:
    frames: dict[str, V2XFrame] = {}
    for split in ("trainval", "test", "train", "val"):
        if not (root / "ImageSets" / f"{split}.txt").is_file():
            continue
        for frame in iter_v2x_frames(root, split):
            frames.setdefault(frame.frame_id, frame)
    if not frames:
        raise ValueError(f"no V2X ImageSets frames found under {root}")
    return list(frames.values())


class V2XRadarIAdapter:
    name = "v2x-radar-i"

    def inspect(self, source: Path | str) -> InspectionResult:
        root = Path(source).resolve()
        images = [
            path
            for path in root.glob("training/image_*/*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        return InspectionResult(
            self.name,
            str(root),
            {
                "radar_frames": len(list(root.glob("training/radar/*.bin"))),
                "lidar_frames": len(list(root.glob("training/velodyne/*.bin"))),
                "images": len(images),
                "label_files": len(list(root.glob("training/label_2/*.txt"))),
                "calibration_files": len(list(root.glob("training/calib/*.txt"))),
            },
        )

    def convert(
        self, source: Path | str, destination: Path | str, options: ConversionOptions
    ) -> Path:
        root = Path(source).resolve()
        output = Path(destination).resolve()
        if options.dry_run:
            return output
        frames = _conversion_frames(root)

        def point_rows():
            for frame in frames:
                for point in read_v2x_radar(frame.radar_path):
                    yield {
                        "scene_id": frame.scene_id,
                        "sensor_id": "radar",
                        "frame_id": frame.frame_id,
                        "timestamp_ns": None,
                        "point_index": int(point["index"]),
                        "coordinate_frame": "sensor_native",
                        "x": float(point["x"]),
                        "y": float(point["y"]),
                        "z": float(point["z"]),
                        "range": float(point["range"]),
                        "radial_velocity": float(point["range_rate"]),
                        "rcs": None,
                        "source_attributes": {},
                    }

        camera_rows = [
            {
                "scene_id": frame.scene_id,
                "device_id": "image_2",
                "frame_id": frame.frame_id,
                "timestamp_ns": None,
                "camera_path": str(frame.camera_path),
                "image_1_path": str(frame.auxiliary_camera_paths[0]),
                "image_3_path": str(frame.auxiliary_camera_paths[1]),
                "calibration_id": frame.frame_id,
            }
            for frame in frames
        ]

        def target_rows():
            for frame in frames:
                for label in frame.labels:
                    camera_x, camera_y, camera_z = label.location_camera_xyz
                    height, width, length = label.dimensions_hwl
                    yield {
                        "scene_id": frame.scene_id,
                        "device_id": "image_2",
                        "frame_id": frame.frame_id,
                        "timestamp_ns": None,
                        "object_id": f"{frame.frame_id}:{label.target_id}",
                        "track_id": None,
                        "source_object_id": str(label.target_id),
                        "class_id": 8 if label.class_id is None else label.class_id,
                        "class_name": label.class_name,
                        "source": "ground_truth",
                        "coordinate_frame": "camera_device",
                        "x": camera_x,
                        "y": camera_z,
                        "z": -camera_y,
                        "length": length,
                        "width": width,
                        "height": height,
                        "yaw": -label.rotation_y,
                        "bbox_xyxy": label.bbox_xyxy,
                        "is_visible_2d": label.is_visible_2d,
                        "source_class": label.source_class,
                        "source_attributes": asdict(label),
                        "quality_flags": ["timestamp_missing", "track_id_missing"],
                    }

        calibrations = {
            frame.frame_id: {
                "P2": frame.calibration.projection.tolist(),
                "R0_rect": frame.calibration.rectification.tolist(),
                "Tr_velo_to_cam": frame.calibration.lidar_to_camera.tolist(),
                "Tr_radar_to_velo": frame.calibration.radar_to_lidar.tolist(),
                "Tr_radar_to_cam": frame.calibration.radar_to_camera.tolist(),
            }
            for frame in frames
        }
        report = ValidationReport(self.name)
        report.set_count("frames", len(frames))
        report.set_count("camera_frames", len(camera_rows))
        report.set_count("source_targets", sum(len(frame.labels) for frame in frames))
        report.set_count("calibration_files", len(calibrations))
        report.warning("timestamps_missing", "V2X-Radar-I does not provide frame timestamps")
        report.warning("track_ids_missing", "target ids are frame-local evaluation identities")
        with CanonicalDatasetWriter(output) as writer:
            writer.write_yaml(
                "dataset.yaml",
                {
                    "name": self.name,
                    "source": str(root),
                    "primary_camera": "image_2",
                    "coordinate_frame": "camera_device",
                    "axes": {"x": "right", "y": "forward", "z": "up"},
                    "source_coordinates_preserved": True,
                },
            )
            point_count = write_records_parquet_stream(
                writer.path("tables/radar_points.parquet"), point_rows()
            )
            write_records_parquet(writer.path("tables/camera_frames.parquet"), camera_rows)
            write_records_parquet_stream(
                writer.path("tables/source_targets.parquet"), target_rows()
            )
            writer.write_json("metadata/calibrations.json", {"frames": calibrations})
            report.set_count("radar_points", point_count)
            report.write(writer.staging)
        return output
