# FastTracker Reproduction Design

## Objective

Reproduce the public FastTracker pipeline as a learning-oriented, executable
project on the local FastTracker benchmark. Use a trained YOLOX detector as the
tracker input, run tracking and standard MOT evaluation on a held-out split,
and compare the ablations exposed by the public implementation.

The target is a verifiable local reproduction, not a claim that the paper's
private detector checkpoint, per-video tuning, or leaderboard numbers have been
recreated.

## Source Baseline

- Work directly in `/data/projects/TrafficFuse/FastTracker` on branch
  `FastTracker`.
- Treat the previously deleted TrafficFuse files as intentionally removed.
- Preserve the author's repository at upstream commit
  `d35eeda120981c7138b70d13f87bcb4f9fbcbe52` as an exact baseline commit.
- Prefer new experiment, preparation, and orchestration files over edits to the
  author's tracker implementation.
- Make only compatibility or wiring edits that are required to execute code the
  author already supplied. Stop changing functional code once the pipeline runs.

## Environment

- Run inside the `trafficfuse:torch2.11.0-cu130-py310-v1` image on the available
  NVIDIA GeForce RTX 5090.
- Use a project-local `.venv` created by `uv`; do not install into
  `/opt/venvs/torch` or another project's environment.
- Pin project dependencies with `pyproject.toml` and `uv.lock`.
- Keep generated datasets, checkpoints, logs, results, and `.venv` out of Git.
- Use an ephemeral container from the same image with read-only mounts for
  `/data/datasets/FastTracker-Benchmark` and the local PyTorch wheel cache. This
  avoids copying the dataset and avoids replacing the long-running
  `trafficfuse` container.

## Dataset Protocol

The local revised dataset contains 12 sequences, 19,480 frames, and 780,739 GT
rows. Its label files list more names than the paper's advertised nine classes.
The GT rows actually contain raw class IDs 1-9, 13, and 14.

Use the nine-class ordering encoded by the author's `DT_CLASS` table:

1. person (raw 1)
2. bike (raw 7)
3. pm/scooter (raw 14)
4. motorbike (raw 8)
5. car (raw 6)
6. truck_small (raw 4)
7. truck_big (raw 5)
8. bus_small (raw 2)
9. bus_big (raw 3)

Exclude `ignore_region` (raw 9) and `heavy_equipment` (raw 13) from detector
training and tracking metrics. Record their counts in the generated manifest.

Because only a `train` partition is public locally, split every sequence
temporally and deterministically: the first 80% of frames for detector training
and the final 20% for validation/tracking. Remap validation frame numbers to
start at one and generate matching MOT ground truth. Never evaluate detector or
tracker results on training frames.

## Execution Pipeline

1. Convert the MOT annotations to COCO train/validation JSON and validation MOT
   ground truth without copying images.
2. Train a nine-class YOLOX-S detector on the training partition. YOLOX-S is
   selected so a complete educational reproduction finishes on one GPU; the
   model choice is reported and is not presented as the paper's private setup.
3. Run the held-out images through the trained detector and the author's
   trackers.
4. Evaluate detector COCO AP and tracker HOTA, MOTA, IDF1, FP, FN, and ID
   switches over all 12 validation sequences.
5. Reuse identical detector predictions for tracker comparisons where possible.

## Ablations

Only claim ablations directly representable by public source code:

- ByteTrack baseline (`byte_tracker.py`).
- FastTracker published core (`fasttracker.py`) with no ROI polygons.
- Class-aware FastTracker (`fasttracker_cls.py` plus `kalman_filter_cls.py`) with
  no ROI polygons.
- Class-aware FastTracker with ROI/direction constraints for configurations that
  provide an applicable ROI.
- Optional GSI post-processing (`tools/GSI.py`) versus the corresponding raw
  class-aware result.

Do not invent missing global-linking code or reverse-engineer unpublished
per-sequence hyperparameters. Label unavailable paper ablations explicitly in
the final report.

## Verification and Deliverables

- Unit tests cover class mapping, temporal split boundaries, COCO records,
  remapped MOT GT, configuration selection, and result-table collection.
- A data smoke test loads a real image and annotation from every sequence.
- A GPU smoke test builds YOLOX, performs a forward/backward step, and exercises
  each public tracker on detector-shaped tensors.
- A short training smoke run precedes full training.
- The final report records source SHA, environment, dataset manifest, commands,
  detector metrics, tracker metrics, ablation table, runtime, limitations, and
  exact output paths.
- Commit the baseline, infrastructure/data preparation, compatibility wiring,
  and final verified reproduction as reviewable Git commits. Do not commit large
  generated artifacts or push the branch.

