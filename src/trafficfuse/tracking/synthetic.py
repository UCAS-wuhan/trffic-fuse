"""Deterministic simulator. Observations and labels are separate return objects."""

import torch


def sequence(wait=120, seed=0, offset=0.0, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    result = []
    previous = {}
    for t in range(wait + 24):
        phase = (
            "entry"
            if t < 6
            else "stop"
            if t < 8
            else "hidden"
            if t < 8 + wait
            else "restart"
            if t < wait + 20
            else "exit"
        )
        targets, rows = [], []
        image = torch.zeros(1, 3, 32, 48)
        for identity in range(2):
            start = 8 + wait + (2 if identity == 0 else 0)
            if t >= wait + 20 + identity:
                continue
            y = 4 + 1.2 * min(t, 5) - 0.1 * min(t, 5) ** 2
            y += max(0, t - start) * 1.3
            position = torch.tensor([2.0 + identity * 4 + offset, y])
            velocity = position - previous.get(identity, position)
            previous[identity] = position
            visible = phase != "hidden"
            targets.append(
                dict(
                    id=identity,
                    position=position.tolist(),
                    velocity=velocity.tolist(),
                    existence=True,
                    position_valid=True,
                    velocity_valid=True,
                    visible=visible,
                )
            )
            if visible:
                xpix, ypix = int(position[0] / 12 * 48), int(position[1] / 24 * 32)
                image[0, identity, max(0, ypix - 2) : ypix + 2, max(0, xpix - 1) : xpix + 2] = 1
            if (t < 7 or t >= start) and phase != "hidden":
                noisy = position + torch.randn(2, generator=generator) * 0.025
                rows.append([*noisy.tolist(), *velocity.tolist(), 1.8, 4.0, 2.5, 0.0])
        radar = torch.tensor(rows).reshape(1, -1, 8)
        frame = dict(
            images=image.to(device),
            radar=radar.to(device),
            radar_mask=torch.ones(1, len(rows), dtype=torch.bool, device=device),
            delta_t=torch.tensor([0.0 if t == 0 else 1.0], device=device),
            homography=torch.tensor([[[1 / 12, 0, 0], [0, 1 / 24, 0], [0, 0, 1.0]]], device=device),
            timestamp=float(t),
            sequence_id=f"synthetic-{seed}",
            vendor_ids=[i + (100 if phase == "restart" else 0) for i in range(len(rows))],
        )
        result.append((frame, dict(targets=targets, complete=True, phase=phase)))
    return result
