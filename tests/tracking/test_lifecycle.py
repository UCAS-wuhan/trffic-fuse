import inspect

import pytest
import torch

from trafficfuse.tracking.model import FusionTracker
from trafficfuse.tracking.runtime import StreamingTracker, TrainingBinder, tracking_loss
from trafficfuse.tracking.synthetic import sequence


def test_binding_keeps_id_even_when_positions_cross_and_unknown_is_masked():
    model = FusionTracker(dim=32, slots=4, births=3)
    binder = TrainingBinder(model)
    frame, gt = sequence(wait=2)[0]
    out = model(frame, binder.state)
    loss = tracking_loss(out, binder, gt)
    assert torch.isfinite(loss)
    binder.advance(out, gt)
    ids = list(binder.ids)
    gt["targets"].reverse()
    out = model(frame, binder.state)
    loss = tracking_loss(out, binder, dict(targets=[], complete=False))
    assert loss.item() == 0
    binder.advance(out, gt)
    assert ids == binder.ids
    binder.state = binder.state.detach()
    assert binder.state.memory.grad_fn is None


def test_streaming_no_gt_reset_and_capacity():
    model = FusionTracker(dim=32, slots=1, births=3)
    tracker = StreamingTracker(model, birth_threshold=0.0, dedup_radius=0.0)
    assert list(inspect.signature(tracker.step).parameters) == ["frame"]
    frame, _ = sequence(wait=2)[0]
    with pytest.raises(OverflowError):
        tracker.step(frame)
    tracker.reset("another")
    assert not tracker.state.valid.any()
    assert tracker.next_id == 1


def test_internal_memory_survives_output_threshold():
    model = FusionTracker(dim=32, slots=4, births=1)
    tracker = StreamingTracker(model, birth_threshold=0.0, output_threshold=1.0, exit_threshold=0.0)
    frame, _ = sequence(wait=2)[0]
    assert tracker.step(frame) == []
    assert tracker.state.valid.sum() == 1
    assert tracker.state.memory.grad_fn is None


def test_training_age_uses_elapsed_seconds():
    model = FusionTracker(dim=32, slots=4, births=3)
    binder = TrainingBinder(model)
    frame, gt = sequence(wait=2)[0]
    binder.advance(model(frame, binder.state), gt, delta_t=0.0)
    binder.advance(model(frame, binder.state), gt, delta_t=2.5)
    assert binder.state.age[0, binder.state.valid[0]].tolist() == [2.5, 2.5]


def test_explicit_exit_in_incomplete_annotation_is_supervised():
    model = FusionTracker(dim=32, slots=4, births=3)
    binder = TrainingBinder(model)
    binder.ids[0] = "known"
    binder.state.valid[0, 0] = True
    frame, _ = sequence(wait=1)[0]
    out = model(frame, binder.state)
    gt = dict(targets=[dict(id="known", existence=False)], complete=False)
    assert tracking_loss(out, binder, gt).item() > 0


def test_birth_positive_weight_strengthens_rare_birth_supervision():
    model = FusionTracker(dim=16, slots=4, births=3)
    binder = TrainingBinder(model)
    f, gt = sequence(wait=1)[0]
    out = model(f, binder.state)
    out["logits"] = torch.zeros_like(out["logits"], requires_grad=True)
    assigned = binder.assignments(out, gt)
    tracking_loss(out, binder, gt, birth_positive_weight=8.0).backward()
    positive = next(iter(assigned))
    negative = next(i for i in range(4, 7) if i not in assigned)
    assert abs(out["logits"].grad[0, positive]) >= 7.9 * abs(out["logits"].grad[0, negative])
