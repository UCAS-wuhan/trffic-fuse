"""Real single-frame observations, explicitly artificial temporal continuity.

No labels are used to aggregate radar points. Camera X/Z is a metric reference
plane, NOT a calibrated road plane. This simulates retention, not real motion.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from trafficfuse.v2x.frames import iter_v2x_frames
from trafficfuse.v2x.geometry import compose_radar_to_camera, transform_points
from trafficfuse.v2x.radar import read_v2x_radar


def aggregate_targets(points_xz, cell_size=2.0):
    """Deterministic voxel aggregation, not vendor tracks or true vehicle boxes."""
    points = np.asarray(points_xz)
    if points.shape != (len(points), 2) or not np.isfinite(points).all() or cell_size <= 0:
        raise ValueError("finite N,2 positions and positive cell size required")
    if not len(points):
        return []
    cells = np.floor(points / cell_size).astype(np.int64)
    result = []
    for index, cell in enumerate(np.unique(cells, axis=0)):
        subset = points[(cells == cell).all(-1)]
        result.append(
            dict(
                position=subset.mean(0).tolist(),
                rectangle_extent=np.ptp(subset, axis=0).tolist(),
                point_count=len(subset),
                age_seconds=0.0,
                vendor_id=index,
            )
        )
    return result


def generate(source, output, wait=120, frame_index=0):
    if wait < 0 or frame_index < 0:
        raise ValueError("nonnegative wait and frame index required")
    frame = iter_v2x_frames(source, "val", max_frames=frame_index + 1)[frame_index]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(frame.camera_path) as image:
        image.convert("RGB").resize((96, 64)).save(output / "observed.png")
    Image.new("RGB", (96, 64)).save(output / "occluded.png")
    points = read_v2x_radar(frame.radar_path)
    xyz = np.column_stack([points["x"], points["y"], points["z"]])
    camera = transform_points(xyz, compose_radar_to_camera(frame.calibration))
    camera = camera[(camera[:, 2] > 0) & (camera[:, 2] < 100)]
    radar = aggregate_targets(camera[:, [0, 2]])
    targets = [
        dict(
            id=f"simulated-{frame.frame_id}-{label.target_id}",
            position=[label.location_camera_xyz[0], label.location_camera_xyz[2]],
            position_valid=True,
            velocity=[0.0, 0.0],
            velocity_valid=True,
            existence=True,
            native_visible_2d=label.is_visible_2d,
        )
        for label in frame.labels
        if label.class_id in (0, 1, 2, 3)
    ]
    with (output / "frames.jsonl").open("w") as stream:
        for t in range(wait + 14):
            hidden = 5 <= t < wait + 5
            exited = t >= wait + 10
            phase = "hidden" if hidden else "exit" if exited else "entry" if t < 5 else "restart"
            observations = (
                []
                if hidden or exited
                else [
                    dict(r, vendor_id=r["vendor_id"] + (10000 if t >= wait + 5 else 0))
                    for r in radar
                ]
            )
            truth = [] if exited else [dict(target, visible=not hidden) for target in targets]
            stream.write(
                json.dumps(
                    dict(
                        timestamp=float(t),
                        image="occluded.png" if hidden or exited else "observed.png",
                        radar=observations,
                        labels=dict(targets=truth, complete=True, phase=phase),
                    )
                )
                + "\n"
            )
    metadata = dict(
        sequence_id=f"v2x-{frame.frame_id}-simulated-wait-{wait}",
        scene_id=f"v2x-frame-{frame.frame_id}",
        split="train",
        frames="frames.jsonl",
        coordinate_frame="camera_xz_metres",
        timestamp_unit="seconds",
        simulation=True,
        source_frame=frame.frame_id,
        limitations="Repeated static real frame. Synthetic IDs, timestamps, "
        "zero velocity and exit. "
        "Radar voxel regions are not vendor targets. No calibrated road plane.",
    )
    (output / "sequence.json").write_text(json.dumps(metadata, indent=2))
    report = dict(
        source_frame=frame.frame_id,
        raw_radar_points=len(points),
        proxy_targets=len(radar),
        supervised_vehicles=len(targets),
        simulated_hidden_seconds=wait,
        real_identity_validation=False,
    )
    (output / "generation-report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="/datasets/V2X-Radar-I")
    parser.add_argument("--output", required=True)
    parser.add_argument("--wait", type=int, default=120)
    parser.add_argument("--frame-index", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(generate(args.source, args.output, args.wait, args.frame_index)))


if __name__ == "__main__":
    main()
