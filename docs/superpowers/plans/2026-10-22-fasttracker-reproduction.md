# FastTracker Reproduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the public FastTracker code with a GPU-trained YOLOX-S detector, held-out FastTrack evaluation, and source-supported ablations.

**Architecture:** Keep the upstream tracker code intact and add a project-local uv environment, deterministic dataset preparation, a FastTrack YOLOX experiment, and thin orchestration/evaluation wrappers. Use the same trafficfuse GPU image for every executable stage and keep all generated artifacts outside Git.

**Tech Stack:** Python 3.10, uv, PyTorch 2.11 CUDA 13.0, YOLOX, FastTracker, TrackEval, pytest

**Spec:** `docs/superpowers/specs/2026-10-22-fasttracker-reproduction-design.md`

## Global Constraints

- Work directly in `/data/projects/TrafficFuse/FastTracker`; do not create a worktree.
- Preserve upstream `d35eeda120981c7138b70d13f87bcb4f9fbcbe52` as the exact baseline commit `7602c23`.
- Use the project-local `.venv`; never modify `/opt/venvs/torch`.
- Prefer additive wrappers/configuration and stop functional edits as soon as the public pipeline runs.
- Exclude raw classes 9 and 13; map the remaining nine classes exactly as specified by the design.
- Use deterministic per-sequence 80/20 temporal train/validation splits.
- Do not claim paper leaderboard reproduction or unavailable ablations.

## Review Focus

- A sequence boundary must reset frame IDs and tracker state; Task 2 tests first/last validation frame IDs per sequence.
- Images referenced by COCO JSON must resolve inside the GPU container; Task 2 loads one image from every sequence.
- Raw labels 9 and 13 must never become detector classes; Task 2 asserts generated category and annotation counts.
- CUDA and compiled extensions must work from `.venv`, not the base environment; Task 1 runs import and forward/backward checks.
- Every ablation must use the same validation split and detector checkpoint; Task 5 validates the run manifest before aggregation.

---

### Task 1: Reproducible uv environment and container runner

**Files:**
- Create: `pyproject.toml`
- Create: `uv.lock`
- Create: `scripts/fasttracker_container.sh`
- Modify: `.gitignore`
- Test: `tests/test_environment_contract.py`

**Interfaces:**
- Consumes: trafficfuse image, local CUDA wheel cache, project and dataset host paths.
- Produces: `.venv/bin/python` and `scripts/fasttracker_container.sh <command...>`.

- [ ] Add a failing contract test asserting pinned Python/dependencies, ignored artifacts, and read-only dataset mount arguments.
- [ ] Run `pytest tests/test_environment_contract.py -v`; expect contract failures.
- [ ] Add uv metadata and the minimal container wrapper, then lock dependencies.
- [ ] Synchronize `.venv` and build/install the YOLOX extension without altering tracker code.
- [ ] Run the contract test, imports, CUDA tensor operation, and one YOLOX-S forward/backward step; expect all to pass on RTX 5090.
- [ ] Commit environment and runner files.

### Task 2: Deterministic FastTrack preparation

**Files:**
- Create: `tools/prepare_fasttrack.py`
- Create: `tests/test_prepare_fasttrack.py`

**Interfaces:**
- Consumes: `prepare_dataset(source: Path, output: Path, train_ratio: float = 0.8) -> Manifest`.
- Produces: COCO `train.json`, COCO `val.json`, remapped validation MOT GT, image links, and `manifest.json`.

- [ ] Write failing tests for nine-class mapping, excluded classes, deterministic split bounds, COCO paths, remapped frame IDs, and malformed GT rows.
- [ ] Run `pytest tests/test_prepare_fasttrack.py -v`; expect missing-interface failures.
- [ ] Implement the converter without copying images.
- [ ] Run unit tests and prepare the full local dataset.
- [ ] Validate COCO with pycocotools and load one real image from each of 12 sequences.
- [ ] Commit preparation code and tests; keep generated data ignored.

### Task 3: FastTrack YOLOX experiment and detector training

**Files:**
- Create: `exps/example/fasttrack/yolox_s.py`
- Create: `tests/test_fasttrack_exp.py`
- Create: `scripts/train_fasttrack.sh`

**Interfaces:**
- Consumes: prepared COCO root from Task 2 and Task 1 container runner.
- Produces: YOLOX-S checkpoints and COCO detector validation metrics.

- [ ] Write a failing test for nine classes, data roots, annotation names, image size, deterministic seed, and bounded worker/batch settings.
- [ ] Run `pytest tests/test_fasttrack_exp.py -v`; expect the experiment module to be absent.
- [ ] Add the smallest experiment subclass and training wrapper needed by upstream `tools/train.py`.
- [ ] Run experiment/dataloader tests and a one-iteration GPU training smoke test.
- [ ] Run the configured full training and detector validation, preserving logs/checkpoints outside Git.
- [ ] Commit experiment and training wrapper.

### Task 4: Minimal tracker compatibility wiring

**Files:**
- Modify: `yolox/tracker/fasttracker_cls.py`
- Modify: `yolox/evaluators/mot_evaluator.py`
- Modify: `tools/track.py`
- Create: `tests/test_tracker_modes.py`

**Interfaces:**
- Consumes: YOLOX detector outputs and tracker mode `byte`, `fast`, or `fast-cls`.
- Produces: MOT-format result files with a fresh tracker at every validation sequence.

- [ ] Write failing tests showing the class-aware tracker uses `kalman_filter_cls`, tracker mode selection is explicit, and false-like CLI values do not enable FastTracker accidentally.
- [ ] Run `pytest tests/test_tracker_modes.py -v`; expect failures against upstream wiring.
- [ ] Make only the import/parser/factory changes necessary to select existing public trackers.
- [ ] Run tracker unit tests and a real-image GPU tracking smoke sequence.
- [ ] Commit the minimal compatibility patch.

### Task 5: Evaluation and public-code ablations

**Files:**
- Create: `tools/evaluate_fasttrack.py`
- Create: `scripts/run_fasttrack_ablations.sh`
- Create: `configs/fasttrack/*.json`
- Create: `tests/test_fasttrack_evaluation.py`

**Interfaces:**
- Consumes: prepared validation GT, one detector checkpoint, tracker results, and run manifests.
- Produces: HOTA/MOTA/IDF1/FP/FN/IDSW per sequence and combined, plus detector/runtime summaries.

- [ ] Write failing tests for MOT result normalization, all-sequence coverage, identical checkpoint/split manifests, and metric-table aggregation.
- [ ] Run `pytest tests/test_fasttrack_evaluation.py -v`; expect missing-interface failures.
- [ ] Add the TrackEval adapter, ablation configs, and orchestration wrapper without changing tracking algorithms.
- [ ] Run evaluator tests and a two-sequence end-to-end smoke evaluation.
- [ ] Run all 12 validation sequences for ByteTrack, FastTracker, class-aware FastTracker, applicable ROI/direction, and GSI variants.
- [ ] Commit evaluation and ablation infrastructure.

### Task 6: Evidence report and final verification

**Files:**
- Modify: `README.md`
- Create: `docs/reproduction-report.md`

**Interfaces:**
- Consumes: committed commands plus generated manifests, logs, metrics, and runtime records.
- Produces: a learning-oriented reproduction guide and evidence-backed final report.

- [ ] Add exact setup, preparation, training, inference, evaluation, and ablation commands to the README/report.
- [ ] Record source SHA, GPU/software versions, dataset revision facts, results, limitations, and generated artifact paths.
- [ ] Run the full pytest suite, environment smoke check, dataset validation, checkpoint load, one end-to-end sequence, and report-consistency checks.
- [ ] Inspect `git diff --check`, ignored artifacts, and Git status; commit only source/docs/lock files.
- [ ] Perform whole-branch review and one evidence-backed fix pass for Critical/Important findings.
- [ ] Create the final reproduction commit and report commit IDs without pushing.

