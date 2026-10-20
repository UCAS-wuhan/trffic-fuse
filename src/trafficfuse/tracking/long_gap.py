"""Optional evidence-based long-gap policy, explicitly NOT a pure neural tracker.

Only current/past vendor target positions are used. Image-only births and exits
are deliberately not asserted by this policy. Unknown exits remain uncertain.
"""

from collections import deque

import torch
from scipy.optimize import linear_sum_assignment


class LongGapTracker:
    def __init__(
        self,
        model,
        retention_seconds=180.0,
        moving_coast_seconds=3.0,
        stop_speed=0.2,
        stop_seconds=1.0,
        association_radius=1.5,
        ambiguity_margin=0.25,
        confirmation_frames=2,
        uncertainty_rate=0.02,
    ):
        if retention_seconds <= 0 or moving_coast_seconds <= 0 or confirmation_frames < 1:
            raise ValueError("positive retention/coast budgets and confirmation count required")
        self.model = model
        self.retention_seconds = retention_seconds
        self.moving_coast_seconds = moving_coast_seconds
        self.stop_speed, self.stop_seconds = stop_speed, stop_seconds
        self.association_radius, self.ambiguity_margin = association_radius, ambiguity_margin
        self.confirmation_frames, self.uncertainty_rate = confirmation_frames, uncertainty_rate
        self.reset(None)

    def reset(self, sequence_id=None):
        self.state = self.model.initial_state(1)
        self.ids = [None] * self.model.slots
        self.last_seen = [None] * self.model.slots
        self.stopped_seconds = [0.0] * self.model.slots
        self.parked = [False] * self.model.slots
        self.pending = []
        self.events = deque(maxlen=256)
        self.next_id, self.sequence_id, self.last_timestamp = 1, sequence_id, None

    @torch.no_grad()
    def step(self, frame):
        if frame["images"].shape[0] != 1:
            raise ValueError("one LongGapTracker per sequence stream")
        if frame["sequence_id"] != self.sequence_id:
            self.reset(frame["sequence_id"])
        timestamp = float(frame["timestamp"])
        if not torch.isfinite(torch.tensor(timestamp)):
            raise ValueError("finite timestamp required")
        dt = 0.0 if self.last_timestamp is None else timestamp - self.last_timestamp
        if dt < 0 or (self.last_timestamp is not None and dt == 0):
            raise ValueError("strictly increasing timestamps required")
        # Actual timestamp elapsed time is authoritative for this causal policy.
        frame = dict(frame, delta_t=frame["images"].new_tensor([dt]))
        self.model.eval()
        out = self.model(frame, self.state)
        raw = frame["radar"][0]
        valid = frame["radar_mask"][0] & torch.isfinite(raw[:, :2]).all(-1)
        valid &= torch.isfinite(raw[:, 7]) & (raw[:, 7] >= 0) & (raw[:, 7] <= 0.5)
        radar = raw[valid]
        active = [i for i, identity in enumerate(self.ids) if identity is not None]
        prior = self.state.position[0].clone()
        for slot in active:
            if not self.parked[slot]:
                prior[slot] += self.state.velocity[0, slot] * dt
        matches, used, near_old = {}, set(), set()
        if active and len(radar):
            distances = torch.cdist(prior[active], radar[:, :2])
            near_old = set(
                torch.nonzero((distances < self.association_radius).any(0)).flatten().tolist()
            )
            rows, cols = linear_sum_assignment(distances.cpu().numpy())
            for row, col in zip(rows, cols, strict=True):
                distance = float(distances[row, col])
                if distance > self.association_radius:
                    continue
                row_alternatives = distances[row].clone()
                col_alternatives = distances[:, col].clone()
                row_alternatives[col], col_alternatives[row] = torch.inf, torch.inf
                if (
                    min(float(row_alternatives.min()), float(col_alternatives.min())) - distance
                    < self.ambiguity_margin
                ):
                    continue
                matches[active[row]] = col
                used.add(col)
        for slot in active:
            if slot in matches:
                observation = radar[matches[slot]]
                elapsed = timestamp - self.last_seen[slot]
                velocity = observation[2:4]
                if not torch.isfinite(velocity).all():
                    velocity = (observation[:2] - self.state.position[0, slot]) / max(elapsed, 1e-6)
                stationary = (
                    float(torch.linalg.vector_norm(velocity)) <= self.stop_speed and elapsed <= 1.5
                )
                self.stopped_seconds[slot] = (
                    self.stopped_seconds[slot] + min(elapsed, dt) if stationary else 0.0
                )
                self.parked[slot] = self.stopped_seconds[slot] >= self.stop_seconds
                self.state.position[0, slot] = observation[:2]
                self.state.velocity[0, slot] = 0 if self.parked[slot] else velocity
                self.state.memory[0, slot] = out["memory"][0, slot]
                self.state.existence[0, slot] = out["logits"][0, slot].sigmoid()
                self.last_seen[slot] = timestamp
            else:
                gap = timestamp - self.last_seen[slot]
                budget = self.retention_seconds if self.parked[slot] else self.moving_coast_seconds
                if gap > budget:
                    self.events.append(
                        dict(
                            timestamp=timestamp,
                            track_id=self.ids[slot],
                            reason="retention_budget_exhausted",
                            confirmed_exit=False,
                        )
                    )
                    self.ids[slot], self.state.valid[0, slot] = None, False
                elif not self.parked[slot]:
                    self.state.position[0, slot] = prior[slot]
                # Parked: EXACT memory, position, velocity, existence bypass.
        # Confirm unmatched observations before birth. Ambiguous old-track
        # neighborhoods are excluded, preventing a second identity on recovery.
        pending_next, pending_used = [], set()
        for col in range(len(radar)):
            if col in used or col in near_old:
                continue
            observation = radar[col]
            choices = [
                (float(torch.linalg.vector_norm(observation[:2] - p["position"])), j)
                for j, p in enumerate(self.pending)
                if j not in pending_used
            ]
            choices.sort()
            count = 1
            if choices and choices[0][0] <= self.association_radius:
                j = choices[0][1]
                pending_used.add(j)
                count = self.pending[j]["count"] + 1
            if count < self.confirmation_frames:
                pending_next.append(dict(position=observation[:2].clone(), count=count))
                continue
            if None not in self.ids:
                raise OverflowError(
                    "long-gap capacity exceeded; increase slots or validate target-list quality"
                )
            slot = self.ids.index(None)
            self.ids[slot], self.next_id = self.next_id, self.next_id + 1
            self.state.valid[0, slot] = True
            self.state.position[0, slot] = observation[:2]
            self.state.velocity[0, slot] = torch.nan_to_num(observation[2:4])
            # New object has its own initialization; no historical memory reuse.
            present = torch.isfinite(observation)
            token = self.model.radar_encoder(
                torch.cat([torch.nan_to_num(observation) / self.model.radar_scale, present.float()])
            )
            self.state.memory[0, slot] = self.model.birth_memory(token)
            self.state.existence[0, slot] = 0.5  # policy evidence, not calibrated probability
            self.state.age[0, slot] = 0
            self.last_seen[slot], self.stopped_seconds[slot], self.parked[slot] = (
                timestamp,
                0.0,
                False,
            )
        if len(pending_next) > self.model.slots:
            raise OverflowError(
                "pending birth capacity exceeded; proxy point regions are not vendor tracks"
            )
        self.pending = pending_next
        self.state.age += dt
        self.state = self.state.detach()
        self.last_timestamp = timestamp
        result = []
        for slot, identity in enumerate(self.ids):
            if identity is None:
                continue
            gap = timestamp - self.last_seen[slot]
            result.append(
                dict(
                    timestamp=timestamp,
                    track_id=identity,
                    position=self.state.position[0, slot].tolist(),
                    velocity=self.state.velocity[0, slot].tolist(),
                    existence=float(self.state.existence[0, slot]),
                    direct_radar_support=gap == 0,
                    last_support=self.last_seen[slot],
                    status="observed"
                    if gap == 0
                    else "parked_unobserved"
                    if self.parked[slot]
                    else "coasting",
                    position_uncertainty_m=0.5 + self.uncertainty_rate * gap,
                    policy="long_gap_v1",
                    existence_calibrated=False,
                )
            )
        return result
