"""Bounded sequence training, boundary-safe resume, streaming export and evaluation."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from .data import read_sequence
from .long_gap import LongGapTracker
from .model import FusionTracker
from .runtime import StreamingTracker, TrainingBinder, tracking_loss
from .synthetic import sequence


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = FusionTracker(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def train(
    path,
    epochs=20,
    wait=8,
    dim=256,
    device="cpu",
    chunk=8,
    resume=None,
    relations=True,
    manifest=None,
    max_seconds=300,
    lr=0.001,
    slots=8,
    births=4,
    birth_positive_weight=8.0,
):
    if epochs < 1 or chunk < 1 or max_seconds <= 0:
        raise ValueError("positive epochs, chunk and time budget required")
    torch.set_num_threads(2)
    torch.manual_seed(7)
    if str(device).startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.2, device)
    config = dict(dim=dim, slots=slots, births=births, relations=relations)
    model = FusionTracker(**config).to(device)
    start_epoch, history = 0, []
    if resume:
        model, checkpoint = load_checkpoint(resume, device)
        config = checkpoint["model_config"]
        start_epoch, history = checkpoint["epoch"], checkpoint["history"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    if resume:
        optimizer.load_state_dict(checkpoint["optimizer"])
    started = time.monotonic()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        binder = TrainingBinder(model)
        frames = read_sequence(manifest, device) if manifest else sequence(wait=wait, device=device)
        total, count, chunk_loss = 0.0, 0, None
        optimizer.zero_grad(set_to_none=True)

        def update(loss, size, binder=binder):
            (loss / size).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            binder.state = binder.state.detach()

        accumulated = 0
        for frame, gt in frames:
            out = model(frame, binder.state)
            loss = tracking_loss(out, binder, gt, birth_positive_weight=birth_positive_weight)
            # Balance events against many static frames, never discard static supervision.
            weight = 0.25 if gt.get("phase") == "hidden" else 1.0
            chunk_loss = weight * loss if chunk_loss is None else chunk_loss + weight * loss
            total += float(loss.detach())
            count += 1
            accumulated += 1
            binder.advance(out, gt, delta_t=float(frame["delta_t"][0]))
            if accumulated == chunk:
                update(chunk_loss, accumulated)
                chunk_loss, accumulated = None, 0
            if time.monotonic() - started > max_seconds:
                # Never label a partial sequence as a resumable completed epoch.
                return dict(history=history, budget_exhausted=True, saved=path.exists())
        if chunk_loss is not None:
            update(chunk_loss, accumulated)
        history.append(total / max(1, count))
        payload = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            epoch=epoch + 1,
            model_config=config,
            history=history,
            resume_policy="sequence_boundary",
            wait=wait,
            seed=7,
            manifest=str(manifest) if manifest else None,
            birth_positive_weight=birth_positive_weight,
        )
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
    return dict(history=history, budget_exhausted=False, saved=True)


class HoldLast:
    """Observation-only nearest-neighbor radar tracker holding last supported position.

    This baseline intentionally has no learned exit signal: false retention is measured.
    """

    def __init__(self):
        self.tracks, self.next_id = {}, 1

    def step(self, frame):
        radar = frame["radar"][0][frame["radar_mask"][0]][:, :2].cpu().numpy()
        remaining = set(self.tracks)
        for point in radar:
            if not np.isfinite(point).all():
                continue
            candidates = sorted(remaining, key=lambda k: np.linalg.norm(point - self.tracks[k]))
            if candidates and np.linalg.norm(point - self.tracks[candidates[0]]) < 2.0:
                identity = candidates[0]
                remaining.remove(identity)
            else:
                identity, self.next_id = self.next_id, self.next_id + 1
            self.tracks[identity] = point.copy()
        return [
            dict(
                timestamp=frame["timestamp"],
                track_id=k,
                position=p.tolist(),
                velocity=[0.0, 0.0],
                existence=1.0,
                direct_radar_support=False,
                last_support=None,
            )
            for k, p in self.tracks.items()
        ]


def metrics(records, truths):
    previous, hidden_start, recovery_candidates = {}, {}, {}
    errors, by_phase, by_gap = [], {}, {"0-10": [], "10-60": [], "60-120": [], "120+": []}
    switches = duplicates = misses = recovery = eligible = false_positive = 0
    false_retention = 0.0
    last_time = None
    for records_at_frame, (frame, gt) in zip(records, truths, strict=True):
        targets = [
            t for t in gt["targets"] if t.get("existence", True) and t.get("position_valid", True)
        ]
        timestamp = frame["timestamp"]
        dt = 0 if last_time is None else timestamp - last_time
        last_time = timestamp
        for target in targets:
            identity = target["id"]
            if not target.get("visible", True) and identity not in hidden_start:
                hidden_start[identity] = timestamp
                if identity in previous:
                    recovery_candidates.setdefault(identity, previous[identity])
        matched = {}
        if targets and records_at_frame:
            distance = np.linalg.norm(
                np.array([r["position"] for r in records_at_frame])[:, None]
                - np.array([t["position"] for t in targets])[None],
                axis=-1,
            )
            rows, cols = linear_sum_assignment(distance)
            for row, col in zip(rows, cols, strict=True):
                if distance[row, col] > 3.0:
                    continue
                target, record = targets[col], records_at_frame[row]
                identity, error = target["id"], float(distance[row, col])
                matched[identity] = record["track_id"]
                switches += int(identity in previous and previous[identity] != record["track_id"])
                previous[identity] = record["track_id"]
                errors.append(error)
                by_phase.setdefault(gt.get("phase", "unspecified"), []).append(error)
                gap = timestamp - hidden_start.get(identity, timestamp)
                key = (
                    "0-10"
                    if gap < 10
                    else "10-60"
                    if gap < 60
                    else "60-120"
                    if gap < 120
                    else "120+"
                )
                by_gap[key].append(error)
            duplicates += sum(
                max(0, int((distance[:, j] < 3.0).sum()) - 1) for j in range(len(targets))
            )
        misses += len(targets) - len(matched)
        if gt.get("complete", False):
            false_positive += len(records_at_frame) - len(matched)
            present_ids = {t["id"] for t in gt["targets"] if t.get("existence", True)}
            departed_tracks = {
                track for identity, track in previous.items() if identity not in present_ids
            }
            false_retention += sum(r["track_id"] in departed_tracks for r in records_at_frame) * dt
        for target in targets:
            identity = target["id"]
            if target.get("visible", True) and identity in hidden_start:
                if identity in recovery_candidates:
                    eligible += 1
                    recovery += int(matched.get(identity) == recovery_candidates[identity])
                hidden_start.pop(identity)
                recovery_candidates.pop(identity, None)

    def summarize(values):
        return dict(count=len(values), mean=float(np.mean(values)) if values else None)

    return dict(
        position_error=summarize(errors),
        phase_error={k: summarize(v) for k, v in by_phase.items()},
        missing_duration_error={k: summarize(v) for k, v in by_gap.items()},
        identity_switches=switches,
        duplicates=duplicates,
        missed_objects=misses,
        unmatched_predictions=false_positive,
        false_retention_object_seconds=false_retention,
        recovered=recovery,
        recovery_eligible=eligible,
        recovery_rate=recovery / eligible if eligible else None,
    )


def preview(frame, predictions, path, history=None):
    image = Image.fromarray(
        (frame["images"][0].detach().cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(
            "uint8"
        )
    ).resize((480, 320))
    canvas = Image.new("RGB", (960, 360), "#151921")
    canvas.paste(image, (0, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (10, 8),
        "Image | metric reference: radar cyan, supported green, predicted orange",
        fill="white",
    )
    radar_rows = frame["radar"][0][frame["radar_mask"][0]].detach().cpu().tolist()
    trails = {}
    for rows in history or []:
        for record in rows:
            trails.setdefault(record["track_id"], []).append(record["position"])
    points = [r[:2] for r in radar_rows if np.isfinite(r[:2]).all()]
    points += [r["position"] for r in predictions]
    points += [p for trail in trails.values() for p in trail]
    limits = np.asarray(points or [[0.0, 0.0], [12.0, 24.0]])
    low, high = limits.min(0) - 2, limits.max(0) + 2

    def screen(point):
        normalized = (np.asarray(point) - low) / (high - low)
        return 500 + normalized[0] * 430, 330 - normalized[1] * 290

    for trail in trails.values():
        if len(trail) > 1:
            draw.line([screen(p) for p in trail], fill="gray", width=1)
    for row in radar_rows:
        if np.isfinite(row[:2]).all():
            x, y = screen(row[:2])
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="cyan")
    for record in predictions:
        x, y = screen(record["position"])
        color = "lime" if record["direct_radar_support"] else "orange"
        draw.rectangle((x - 5, y - 5, x + 5, y + 5), outline=color, width=2)
        draw.text((x + 7, y), str(record["track_id"]), fill=color)
    canvas.save(path)


def evaluate(
    model,
    wait=120,
    output="outputs/tracking-eval",
    no_relation_model=None,
    manifest=None,
    mode="network",
    retention_seconds=180.0,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    frames = (
        list(read_sequence(manifest, device)) if manifest else sequence(wait=wait, device=device)
    )
    reports = {}
    primary = "long_gap" if mode == "long-gap" else "full"
    primary_tracker = (
        LongGapTracker(model, retention_seconds=retention_seconds)
        if mode == "long-gap"
        else StreamingTracker(model)
    )
    modes = [(primary, primary_tracker), ("hold_last", HoldLast())]
    if no_relation_model is not None:
        modes.append(("no_relation", StreamingTracker(no_relation_model)))
    for name, tracker in modes:
        started = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        records = [tracker.step(frame) for frame, gt in frames]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        report = metrics(records, frames)
        report["milliseconds_per_frame"] = (time.monotonic() - started) * 1000 / max(1, len(frames))
        report["peak_cuda_bytes"] = (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        )
        reports[name] = report
        with (output / ("tracks.jsonl" if name == primary else f"{name}.jsonl")).open(
            "w"
        ) as stream:
            for (frame, _), rows in zip(frames, records, strict=True):
                stream.write(
                    json.dumps(
                        dict(
                            timestamp=frame["timestamp"],
                            sequence_id=frame["sequence_id"],
                            tracks=rows,
                        )
                    )
                    + "\n"
                )
        if name == primary and frames:
            index = min(10, len(frames) - 1)
            preview(frames[index][0], records[index], output / "preview.png", records[: index + 1])
            observed_index = min(3, len(frames) - 1)
            preview(
                frames[observed_index][0],
                records[observed_index],
                output / "observed.png",
                records[: observed_index + 1],
            )
    (output / "metrics.json").write_text(json.dumps(reports, indent=2))
    return reports
