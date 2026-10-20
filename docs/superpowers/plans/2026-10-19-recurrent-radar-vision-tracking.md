# Recurrent Radar–Vision Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a runnable PyTorch recurrent radar–vision tracker with synthetic validation, bounded training, streaming lifecycle management, evaluation, visualization, documentation, and local commits.

**Architecture:** Focused modules under `trafficfuse.tracking` implement validated frame/state contracts, spatial encoders and geometry-aware attention, recurrent state updates, training-only identity binding, and GT-free streaming lifecycle management. A deterministic synthetic source drives tests and bounded overfit validation; a strict JSONL adapter is the vendor-data boundary.

**Tech Stack:** Python 3.10, PyTorch, NumPy, Pillow, PyYAML, pytest, SciPy where assignment is required.

**Spec:** `docs/superpowers/specs/2026-10-19-recurrent-radar-vision-tracking-design.md`

## 执行记录（2026-10-20）

已实现核心、接口、绑定/损失、TBPTT、检查点、流式入口、三组评估、可视化与文档。
实际文件合并为 model.py、runtime.py、pipeline.py、data.py、synthetic.py 与统一 __main__.py。
用户确认使用现有 GPU PyTorch，撤销初期 CPU 环境方案；训练不安装或替换 torch。
用户确认公司数据不在本机，新增 v2x_simulation.py 从真实点迹独立聚合代理目标，并显式模拟静态缺失序列。
最终151项测试通过。短程训练与两分钟模拟均已执行，但行为验收未通过；具体证据以 docs/validation-report.md 为准。
因此“实现已交付”不意味着本计划最初的学习效果目标已实现；不把任务复选框全部打勾掩盖失败。

## Global Constraints

- Preserve existing Git history and unrelated dirty files; never stage `.gitignore` or Depth Anything documents.
- Do not modify datasets, weights, credentials, global environments, or symlink targets.
- Model inference accepts only current observations and recurrent state, never GT or future labels.
- Use `D=256` in the normal configuration and smaller explicit smoke-test values only for bounded CPU validation.
- Missing radar fields always carry presence masks; vendor IDs are metadata, never model features.
- Capacity overflow is explicit; no vehicle is silently dropped.

## Review Focus

- A batch element with zero radar rows must use the no-match token and stay finite.
- Invalid/out-of-frame road projection must degrade to global visual attention without equating a ground contact with a box center.
- Birth memory must never be combined with historical memory by shared indices.
- Long missing-observation runs must not grow cached history or autograd graphs during streaming.
- Lifecycle retirement must depend on predicted existence patience, not a radar-missing counter.

---

### Task 1: Contracts, projection and synthetic sequences

**Files:**
- Create: `src/trafficfuse/tracking/types.py`
- Create: `src/trafficfuse/tracking/geometry.py`
- Create: `src/trafficfuse/tracking/synthetic.py`
- Create: `src/trafficfuse/tracking/data.py`
- Test: `tests/tracking/test_data_geometry_synthetic.py`

**Interfaces:**
- Produces: `FrameBatch`, `TrackState`, `GroundTruthBatch`, `project_road_points`, `SyntheticQueueDataset`, `JsonSequenceDataset`.

- [ ] Write tests for strict masks/shapes, zero radar, valid/invalid projection, deterministic stop/occlusion/reappearance with changed vendor ID, and GT separation.
- [ ] Run those tests and confirm failure because the tracking package does not exist.
- [ ] Implement the minimal validated dataclasses, homography projection, deterministic generator and strict manifest adapter.
- [ ] Run the task tests and the existing suite; expect all available tests to pass.
- [ ] Commit the task files and data-contract documentation.

### Task 2: Geometry-aware recurrent fusion model

**Files:**
- Create: `src/trafficfuse/tracking/model.py`
- Create: `src/trafficfuse/tracking/__init__.py`
- Test: `tests/tracking/test_model.py`

**Interfaces:**
- Consumes: `FrameBatch`, `TrackState`, `project_road_points` from Task 1.
- Produces: `RecurrentFusionTracker.forward(frame, state) -> ModelOutput`, `initial_state`, and `detach_state`.

- [ ] Write tests for empty/padded/permuted radar, no history, finite outputs, exact gate bypass, correct birth initialization, branch gradients, detach, and batch isolation.
- [ ] Run tests and confirm missing-model failures.
- [ ] Implement spatial CNN tokens, radar MLP with presence bits, no-match cross-attention, geometry biases, fusion, relation attention, gated old memory, independent birth memory, and dynamics heads.
- [ ] Run focused and full suites; expect passing results without NaNs or warnings.
- [ ] Commit model and tests.

### Task 3: Training assignment, losses, TBPTT and checkpoints

**Files:**
- Create: `src/trafficfuse/tracking/losses.py`
- Create: `src/trafficfuse/tracking/training.py`
- Create: `src/trafficfuse/tracking/train_cli.py`
- Test: `tests/tracking/test_training.py`

**Interfaces:**
- Consumes: model outputs and GT batches.
- Produces: stable `TrainingSlotBinder`, masked `TrackingLoss`, `train_sequence`, checkpoint save/load and CLI.

- [ ] Write tests for persistent ID binding, birth-only assignment, unknown masks, no-vehicle frames, detached chunk carry, gradient update, and boundary-safe resume metadata.
- [ ] Run tests and confirm missing-training failures.
- [ ] Implement assignment, weighted losses, TBPTT, modality-loss augmentation hooks, checkpointing, and bounded training CLI.
- [ ] Run focused/full tests and commit.

### Task 4: GT-free streaming lifecycle, export and evaluation

**Files:**
- Create: `src/trafficfuse/tracking/streaming.py`
- Create: `src/trafficfuse/tracking/evaluation.py`
- Create: `src/trafficfuse/tracking/infer_cli.py`
- Create: `src/trafficfuse/tracking/eval_cli.py`
- Test: `tests/tracking/test_streaming_evaluation.py`

**Interfaces:**
- Produces: `StreamingTracker.step(frame)`, `reset`, JSONL export, grouped tracking metrics, hold-last and no-relation ablations.

- [ ] Write tests proving no GT argument/path, monotonic IDs, reset/batch isolation, existence-patience retirement, deduplication, explicit capacity failure, and export schema.
- [ ] Run tests and confirm missing-streaming failures.
- [ ] Implement lifecycle policy, streaming CLIs, metrics and baselines.
- [ ] Run focused/full tests and commit.

### Task 5: Visualization, configuration and user documentation

**Files:**
- Create: `src/trafficfuse/tracking/visualization.py`
- Create: `configs/recurrent-tracker.yaml`
- Create: `docs/design.md`
- Create: `docs/context.md`
- Modify: `README.md`
- Modify: `pyproject.toml`
- Test: `tests/tracking/test_cli_visualization.py`

**Interfaces:**
- Produces: executable entry points, road/image overlay PNGs, reproducible configuration and commands.

- [ ] Write behavior tests for configuration loading, CLI help, JSONL outputs and non-empty visualization artifacts.
- [ ] Run tests and confirm missing behavior.
- [ ] Implement visualization/config/entry points and document environment, data schema, train/infer/eval commands and limitations.
- [ ] Run focused/full tests and commit.

### Task 6: Bounded validation and report

**Files:**
- Create: `scripts/run_tracking_smoke.sh`
- Create: `docs/validation-report.md`
- Generate (ignored): `outputs/recurrent-tracker-smoke/*`

**Interfaces:**
- Consumes all prior tasks and produces fresh reproducible evidence.

- [ ] Run lint and the complete test suite and record exact counts.
- [ ] Run a bounded CPU short-sequence overfit with explicit epochs/steps and record loss plus learned-behavior metrics.
- [ ] Stream a deterministic long-loss sequence without reset; record identity recovery, duplicates, grouped position errors, runtime and memory trend.
- [ ] Run hold-last, no-relation and full-model comparisons; distinguish trained behavior from structural checks.
- [ ] Run a real V2X calibration projection smoke check, while explicitly declining unsupported real identity validation.
- [ ] Write the validation report, self-review the complete diff, verify again, and commit only task files.
