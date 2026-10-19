import torch

from trafficfuse.tracking.model import FusionTracker, blend_memory
from trafficfuse.tracking.synthetic import sequence


def test_empty_padding_permutation_and_backward():
    torch.manual_seed(3)
    model = FusionTracker(dim=32, slots=4, births=3)
    frame, _ = sequence(wait=3)[0]
    state = model.initial_state(1)
    output = model(frame, state)
    assert output["position"].shape == (1, 7, 2)
    assert torch.isfinite(output["memory"]).all()
    permuted = dict(frame)
    permuted["radar"] = frame["radar"].flip(1)
    permuted["radar_mask"] = frame["radar_mask"].flip(1)
    assert torch.allclose(output["memory"], model(permuted, state)["memory"], atol=1e-5)
    padded = dict(frame)
    padded["radar"] = torch.cat([frame["radar"], torch.full((1, 1, 8), float("nan"))], 1)
    padded["radar_mask"] = torch.cat([frame["radar_mask"], torch.zeros(1, 1, dtype=torch.bool)], 1)
    assert torch.allclose(output["memory"], model(padded, state)["memory"], atol=1e-5)
    empty = dict(frame, radar=torch.zeros(1, 0, 8), radar_mask=torch.zeros(1, 0, dtype=torch.bool))
    assert torch.isfinite(model(empty, state)["memory"]).all()
    output["position"].square().mean().backward()
    for module in [
        model.image_encoder,
        model.radar_encoder,
        model.fusion,
        model.relation,
        model.birth_memory,
    ]:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_gate_exact_and_state_detach():
    model = FusionTracker(dim=32, slots=4, births=3)
    state = model.initial_state(2)
    state.memory.requires_grad_()
    state.memory = state.memory + 1
    detached = state.detach()
    assert detached.memory.grad_fn is None
    assert torch.equal(detached.memory, state.memory)
    assert torch.equal(
        blend_memory(state.memory, state.memory * 3, torch.zeros_like(state.memory)), state.memory
    )


def test_synthetic_long_wait_and_separate_ground_truth():
    frames = sequence(wait=120)
    missing = [gt for frame, gt in frames if gt["phase"] == "hidden"]
    assert len(missing) == 120
    for frame, gt in frames:
        assert "targets" not in frame
        if gt["phase"] == "hidden":
            assert not frame["radar_mask"].any()
            assert len(gt["targets"]) == 2


def test_projection_front_back_and_outside():
    from trafficfuse.tracking.model import project

    points = torch.tensor([[[0.2, 0.3], [2.0, 0.3]]])
    uv, valid = project(points, torch.eye(3)[None])
    assert torch.allclose(uv[0, 0], torch.tensor([0.2, 0.3]))
    assert valid.tolist() == [[True, False]]
    assert not project(points, -torch.eye(3)[None])[1].any()
    assert not project(points, torch.full((1, 3, 3), float("nan")))[1].any()


def test_batch_isolation_and_historical_memory_gradients():
    torch.manual_seed(8)
    model = FusionTracker(dim=32, slots=4, births=3)
    frame, _ = sequence(wait=1)[0]
    batch = {
        key: value.repeat(2, *([1] * (value.ndim - 1))) if torch.is_tensor(value) else value
        for key, value in frame.items()
    }
    state = model.initial_state(2)
    state.valid[:] = True
    original = model(batch, state)
    original["position"].sum().backward()
    for module in [model.gate, model.candidate]:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    changed = dict(batch, images=batch["images"].clone())
    changed["images"][1] *= 0
    state.memory[1] += 10
    after = model(changed, state)
    assert torch.allclose(original["position"][0], after["position"][0], atol=1e-6)


def test_birth_path_independent_of_invalid_historical_memory():
    model = FusionTracker(dim=32, slots=4, births=3, relations=False)
    frame, _ = sequence(wait=1)[0]
    state = model.initial_state(1)
    first = model(frame, state)["memory"][:, 4:]
    state.memory += 100
    second = model(frame, state)["memory"][:, 4:]
    assert torch.equal(first, second)
