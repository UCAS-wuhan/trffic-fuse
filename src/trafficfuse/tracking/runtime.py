"""Training-only identity binding and an independent, GT-free streaming manager."""

import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from .model import TrackState


def gather_state(out, indices, valid, age):
    """Copy whole candidate rows, never mix birth and historical memory indices."""
    return TrackState(
        out["memory"][:, indices],
        out["position"][:, indices],
        out["velocity"][:, indices],
        out["logits"][:, indices].sigmoid(),
        valid,
        age,
    )


class TrainingBinder:
    """One sequence per binder. Batch training uses independent binders per sequence."""

    def __init__(self, model):
        self.model = model
        self.state = model.initial_state(1)
        self.ids = [None] * model.slots

    def assignments(self, out, gt):
        targets = {
            t["id"]: t
            for t in gt["targets"]
            if t.get("existence", True) and t.get("existence_valid", True)
        }
        assignment = {
            i: targets[identity] for i, identity in enumerate(self.ids) if identity in targets
        }
        unseen = [
            t
            for identity, t in targets.items()
            if identity not in self.ids and t.get("position_valid", True)
        ]
        if len(unseen) > self.model.births:
            raise OverflowError("new labelled objects exceed birth query capacity")
        if unseen:
            pos = out["position"][0, self.model.slots :].detach()
            truth = pos.new_tensor([t["position"] for t in unseen])
            cost = torch.cdist(pos, truth).cpu().numpy()
            rows, cols = linear_sum_assignment(cost)
            assignment.update(
                {self.model.slots + int(r): unseen[int(c)] for r, c in zip(rows, cols, strict=True)}
            )
        return assignment

    def advance(self, out, gt, delta_t=1.0):
        assigned = self.assignments(out, gt)
        indices = list(range(self.model.slots))
        ids = list(self.ids)
        explicit = {t["id"]: t for t in gt["targets"]}
        if gt.get("complete", False):
            for i in range(self.model.slots):
                if i not in assigned and self.ids[i] not in explicit:
                    ids[i] = None
        for i, identity in enumerate(ids):
            item = explicit.get(identity)
            if item and item.get("existence_valid", True) and not item.get("existence", True):
                ids[i] = None
        for index, target in assigned.items():
            if index < self.model.slots:
                continue
            if None not in ids:
                raise OverflowError("labelled tracks exceed persistent capacity")
            slot = ids.index(None)
            indices[slot], ids[slot] = index, target["id"]
        valid = torch.tensor(
            [[identity is not None for identity in ids]], device=out["memory"].device
        )
        age = self.state.age + delta_t
        for i, index in enumerate(indices):
            if index >= self.model.slots:
                age[:, i] = 0
        self.state = gather_state(out, indices, valid, age)
        self.ids = ids


def tracking_loss(out, binder, gt, birth_positive_weight=8.0):
    assignment = binder.assignments(out, gt)
    logits = out["logits"][0]
    target = torch.zeros_like(logits)
    known = torch.zeros_like(logits, dtype=torch.bool)
    if gt.get("complete", False):
        known[binder.model.slots :] = True
        known[: binder.model.slots] = binder.state.valid[0]
    explicit = {t["id"]: t for t in gt["targets"]}
    for i, identity in enumerate(binder.ids):
        if identity in explicit:
            item = explicit[identity]
            known[i] = item.get("existence_valid", True)
            target[i] = float(item.get("existence", True))
    # When any object is explicitly uncertain, unassigned births cannot safely
    # be treated as negatives even if the rest of the frame is exhaustive.
    if any(
        not item.get("existence_valid", True)
        or (
            item.get("existence", True)
            and item["id"] not in binder.ids
            and not item.get("position_valid", True)
        )
        for item in gt["targets"]
    ):
        known[binder.model.slots :] = False
    regression = logits.sum() * 0
    for index, item in assignment.items():
        known[index], target[index] = True, 1
        if item.get("position_valid", True):
            regression = regression + F.smooth_l1_loss(
                out["position"][0, index], logits.new_tensor(item["position"])
            )
        if item.get("velocity_valid", False):
            regression = regression + 0.5 * F.smooth_l1_loss(
                out["velocity"][0, index], logits.new_tensor(item["velocity"])
            )
    weights = torch.ones_like(logits)
    weights[binder.model.slots :] = torch.where(
        target[binder.model.slots :] > 0, birth_positive_weight, 1.0
    )
    classification = (
        F.binary_cross_entropy_with_logits(logits[known], target[known], weight=weights[known])
        if known.any()
        else logits.sum() * 0
    )
    return classification + regression / max(1, len(assignment))


class StreamingTracker:
    """Conservative dedup is explicit postprocessing, not learned identity proof.

    last_support is updated only by mutual unique geometric radar association,
    with finite positions and a distance/age gate; attention weights are not
    interpreted as reliability. This is observation evidence, not exact truth.
    """

    def __init__(
        self,
        model,
        birth_threshold=0.65,
        output_threshold=0.3,
        exit_threshold=0.15,
        exit_patience=8.0,
        dedup_radius=1.5,
    ):
        self.model = model
        self.birth_threshold, self.output_threshold = birth_threshold, output_threshold
        self.exit_threshold, self.exit_patience, self.dedup_radius = (
            exit_threshold,
            exit_patience,
            dedup_radius,
        )
        self.reset(None)

    def reset(self, sequence_id=None):
        self.state = self.model.initial_state(1)
        self.ids = [None] * self.model.slots
        self.low = [0.0] * self.model.slots
        self.last_support = [None] * self.model.slots
        self.next_id, self.sequence_id, self.last_timestamp = 1, sequence_id, None

    @torch.no_grad()
    def step(self, frame):
        if frame["images"].shape[0] != 1:
            raise ValueError("use one independent StreamingTracker per batch stream")
        if frame["sequence_id"] != self.sequence_id:
            self.reset(frame["sequence_id"])
        timestamp = float(frame["timestamp"])
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            raise ValueError("timestamps must strictly increase within a sequence")
        self.model.eval()
        out = self.model(frame, self.state)
        probs, positions = out["logits"][0].sigmoid(), out["position"][0]
        dt = float(frame["delta_t"][0])
        ids, low, last_support = list(self.ids), list(self.low), list(self.last_support)
        for i, identity in enumerate(ids):
            if identity is not None:
                low[i] = low[i] + dt if probs[i] < self.exit_threshold else 0.0
                if low[i] >= self.exit_patience:
                    ids[i], last_support[i] = None, None
        indices = list(range(self.model.slots))
        accepted = [i for i, identity in enumerate(ids) if identity is not None]
        births = sorted(
            range(self.model.slots, len(probs)), key=lambda i: float(probs[i]), reverse=True
        )
        for index in births:
            if probs[index] < self.birth_threshold:
                continue
            if any(
                torch.linalg.vector_norm(positions[index] - positions[j]) < self.dedup_radius
                for j in accepted
            ):
                continue
            if None not in ids:
                raise OverflowError("accepted tracks exceed persistent capacity; increase slots")
            slot = ids.index(None)
            indices[slot], ids[slot], low[slot] = index, self.next_id, 0.0
            last_support[slot] = None
            self.next_id += 1
            accepted.append(index)
        valid = torch.tensor([[identity is not None for identity in ids]], device=positions.device)
        age = self.state.age + dt
        for i, index in enumerate(indices):
            if index >= self.model.slots:
                age[:, i] = 0
        state = gather_state(out, indices, valid, age).detach()
        radar = frame["radar"][0]
        mask = frame["radar_mask"][0] & torch.isfinite(radar[:, :2]).all(-1)
        mask &= torch.isfinite(radar[:, 7]) & (radar[:, 7].abs() <= 0.5)
        radar = radar[mask]
        supported = set()
        active = [i for i, identity in enumerate(ids) if identity is not None]
        if len(radar) and active:
            distance = torch.cdist(state.position[0, active], radar[:, :2])
            for row, slot in enumerate(active):
                col = int(distance[row].argmin())
                if distance[row, col] < 1.5 and int(distance[:, col].argmin()) == row:
                    last_support[slot] = timestamp
                    supported.add(slot)
        self.ids, self.low, self.last_support = ids, low, last_support
        self.state, self.last_timestamp = state, timestamp
        return [
            dict(
                timestamp=timestamp,
                track_id=ids[i],
                position=state.position[0, i].tolist(),
                velocity=state.velocity[0, i].tolist(),
                existence=float(state.existence[0, i]),
                direct_radar_support=i in supported,
                last_support=last_support[i],
            )
            for i in active
            if state.existence[0, i] >= self.output_threshold
        ]
