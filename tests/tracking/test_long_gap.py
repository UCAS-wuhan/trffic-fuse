import pytest
import torch

from trafficfuse.tracking.long_gap import LongGapTracker
from trafficfuse.tracking.model import FusionTracker


def frame(t, positions, speeds=None):
    rows = [
        [x, y, *(speeds[i] if speeds else [float("nan")] * 2), 2.0, 4.0, 2.0, 0.0]
        for i, (x, y) in enumerate(positions)
    ]
    return dict(
        images=torch.zeros(1, 3, 32, 48),
        radar=torch.tensor(rows).reshape(1, -1, 8),
        radar_mask=torch.ones(1, len(rows), dtype=torch.bool),
        delta_t=torch.tensor([1.0]),
        timestamp=float(t),
        sequence_id="test",
    )


def test_stopped_track_survives_120_seconds_and_recovers_original_id():
    tracker = LongGapTracker(FusionTracker(dim=16, slots=4, births=2))
    for t in range(5):
        result = tracker.step(frame(t, [[2.0, 8.0]], [[0.0, 0.0]]))
    identity = result[0]["track_id"]
    memory = tracker.state.memory.clone()
    for t in range(5, 125):
        result = tracker.step(frame(t, []))
        assert len(result) == 1 and result[0]["track_id"] == identity
        assert result[0]["position"] == [2.0, 8.0]
        assert result[0]["status"] == "parked_unobserved"
    assert torch.equal(memory, tracker.state.memory)
    assert result[0]["position_uncertainty_m"] > 0.5
    result = tracker.step(frame(125, [[2.1, 8.2]], [[0.0, 1.0]]))
    assert len(result) == 1 and result[0]["track_id"] == identity
    assert result[0]["status"] == "observed"


def test_neighbor_starts_without_stealing_hidden_identity():
    tracker = LongGapTracker(FusionTracker(dim=16, slots=4, births=2))
    for t in range(5):
        result = tracker.step(frame(t, [[0.0, 8.0], [4.0, 8.0]], [[0.0, 0.0], [0.0, 0.0]]))
    original = {tuple(r["position"]): r["track_id"] for r in result}
    for t in range(5, 15):
        result = tracker.step(frame(t, [[4.0, 8.0 + (t - 4) * 0.5]], [[0.0, 0.5]]))
    stopped = [r for r in result if r["track_id"] == original[(0.0, 8.0)]][0]
    assert stopped["position"] == [0.0, 8.0]
    result = tracker.step(frame(15, [[0.0, 8.3], [4.0, 13.5]], [[0.0, 0.5], [0.0, 0.5]]))
    assert len(result) == 2
    assert {r["track_id"] for r in result} == set(original.values())


def test_sequence_reset_and_no_claim_of_unlimited_memory():
    tracker = LongGapTracker(FusionTracker(dim=16, slots=4, births=2), retention_seconds=3.0)
    for t in range(5):
        tracker.step(frame(t, [[0.0, 8.0]], [[0.0, 0.0]]))
    result = tracker.step(frame(9, []))
    assert result == []
    assert tracker.events[-1]["reason"] == "retention_budget_exhausted"
    f = frame(0, [])
    f["sequence_id"] = "new"
    assert tracker.step(f) == [] and not tracker.state.valid.any()


@pytest.mark.parametrize("age", [-0.1, 0.6, float("nan")])
def test_future_stale_or_unknown_age_cannot_confirm_birth(age):
    tracker = LongGapTracker(FusionTracker(dim=16, slots=4, births=2))
    for t in range(4):
        f = frame(t, [[0.0, 8.0]])
        f["radar"][..., 7] = age
        assert tracker.step(f) == []


def test_ambiguous_recovery_does_not_overwrite_or_duplicate_old_tracks():
    tracker = LongGapTracker(FusionTracker(dim=16, slots=4, births=2))
    for t in range(5):
        tracker.step(frame(t, [[0.0, 8.0], [2.0, 8.0]], [[0.0, 0.0], [0.0, 0.0]]))
    result = tracker.step(frame(6, [[1.0, 8.0]], [[0.0, 0.0]]))
    assert len(result) == 2
    assert {tuple(r["position"]) for r in result} == {(0.0, 8.0), (2.0, 8.0)}
    assert not any(r["direct_radar_support"] for r in result)


def test_capacity_overflow_is_explicit():
    tracker = LongGapTracker(FusionTracker(dim=16, slots=1, births=2), confirmation_frames=1)
    with pytest.raises(OverflowError, match="capacity"):
        tracker.step(frame(0, [[0.0, 8.0], [4.0, 8.0]]))


def test_sparse_positions_do_not_establish_stopped_evidence():
    tracker = LongGapTracker(FusionTracker(dim=16, slots=4, births=2))
    tracker.step(frame(0, [[0.0, 8.0]]))
    tracker.step(frame(1, [[0.0, 8.0]]))
    tracker.step(frame(4, [[0.0, 8.0]]))
    assert not any(tracker.parked)
    assert tracker.step(frame(8, [])) == []
