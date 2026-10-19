"""Differentiable fusion. IDs and lifecycle decisions are outside the network.

Radar columns: road x,y, vx,vy, rectangle width,length, log1p(count), age.
NaN marks unavailable attributes; padding is separately masked. All units SI.
"""

import math
from dataclasses import dataclass, fields

import torch
from torch import nn


@dataclass
class TrackState:
    memory: torch.Tensor
    position: torch.Tensor
    velocity: torch.Tensor
    existence: torch.Tensor
    valid: torch.Tensor
    age: torch.Tensor

    def detach(self):
        return TrackState(**{f.name: getattr(self, f.name).detach() for f in fields(self)})


def blend_memory(old, candidate, gate):
    """No normalization or projection after this exact bypass."""
    return (1 - gate) * old + gate * candidate


def mlp(i, d, o=None):
    return nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, o or d))


def project(points, homography):
    """Road-plane contact to normalized image coordinates, not box centers.

    H maps [road_x, road_y, 1] to [u*depth,v*depth,depth], u,v in [0,1].
    Depth must be positive. Invalid calibration disables the spatial prior.
    """
    xyz = torch.cat([points, torch.ones_like(points[..., :1])], -1)
    uvw = xyz @ torch.nan_to_num(homography).transpose(-1, -2)
    uv = uvw[..., :2] / uvw[..., 2:].clamp_min(1e-6)
    valid = (uvw[..., 2] > 1e-6) & torch.isfinite(homography).all((-1, -2))[:, None]
    valid &= ((uv >= 0) & (uv <= 1)).all(-1)
    return torch.nan_to_num(uv), valid


class Attention(nn.Module):
    def __init__(self, dim, geometry_dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.bias = mlp(geometry_dim, dim // 2, 1)
        self.null = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, q, tokens, geometry, mask, extra_bias=None):
        b, n, d = q.shape
        keys = torch.cat([tokens, self.null.expand(b, -1, -1)], 1)
        score = self.query(q) @ self.key(keys).transpose(-1, -2) / math.sqrt(d)
        bias = self.bias(geometry).squeeze(-1)
        if extra_bias is not None:
            bias = bias + extra_bias
        score = score + torch.cat([bias, bias.new_zeros(b, n, 1)], -1)
        valid = torch.cat([mask, torch.ones(b, 1, dtype=torch.bool, device=q.device)], 1)
        weights = score.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        return weights @ self.value(keys), 1 - weights[..., -1]


class FusionTracker(nn.Module):
    def __init__(self, dim=256, slots=32, births=8, relations=True):
        super().__init__()
        self.dim, self.slots, self.births, self.relations = dim, slots, births, relations
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, dim // 2, 5, 4, 2), nn.GELU(), nn.Conv2d(dim // 2, dim, 3, 2, 1), nn.GELU()
        )
        self.image_position = mlp(2, dim)
        self.radar_encoder = mlp(16, dim)
        self.state_encoder = mlp(6, dim)
        self.birth_queries = nn.Parameter(torch.randn(births, dim) * 0.02)
        self.birth_references = nn.Parameter(torch.randn(births, 2))
        self.radar_attention = Attention(dim, 7)
        self.visual_attention = Attention(dim, 3)
        self.fusion = mlp(3 * dim + 3, dim)
        self.relation = Attention(dim, 4)
        self.candidate = mlp(2 * dim, dim)
        self.gate = mlp(2 * dim + 3, dim)
        self.birth_memory = mlp(dim, dim)
        self.position_head = mlp(2 * dim, dim, 2)
        self.velocity_head = mlp(2 * dim, dim, 2)
        self.existence_head = mlp(2 * dim, dim, 1)
        self.register_buffer(
            "radar_scale", torch.tensor([20.0, 40.0, 10.0, 10.0, 4.0, 8.0, 5.0, 2.0])
        )

    def initial_state(self, batch, device=None):
        device = device or self.birth_queries.device

        def z(*shape):
            return torch.zeros(*shape, device=device)

        return TrackState(
            z(batch, self.slots, self.dim),
            z(batch, self.slots, 2),
            z(batch, self.slots, 2),
            z(batch, self.slots),
            z(batch, self.slots).bool(),
            z(batch, self.slots),
        )

    def forward(self, frame, state):
        images, raw, mask = frame["images"], frame["radar"], frame["radar_mask"]
        b = images.shape[0]
        dt = frame["delta_t"].reshape(b, 1, 1)
        if (dt < 0).any() or not torch.isfinite(dt).all():
            raise ValueError("delta_t must be finite and nonnegative")
        if raw.shape != (*mask.shape, 8) or mask.dtype != torch.bool:
            raise ValueError("radar must be B,M,8 with boolean B,M mask")
        present = torch.isfinite(raw) & mask[..., None]
        attrs = torch.where(present, raw, torch.zeros_like(raw))
        tokens = self.radar_encoder(torch.cat([attrs / self.radar_scale, present.float()], -1))
        prior_old = state.position + state.velocity * dt
        prior = torch.cat([prior_old, self.birth_references[None].expand(b, -1, -1)], 1)
        velocity = torch.cat([state.velocity, images.new_zeros(b, self.births, 2)], 1)
        age = state.age + dt.squeeze(-1)
        old = state.memory + self.state_encoder(
            torch.cat(
                [
                    prior_old / 40,
                    state.velocity / 10,
                    age[..., None] / 120,
                    dt.expand(-1, self.slots, -1),
                ],
                -1,
            )
        )
        q = torch.cat([old, self.birth_queries[None].expand(b, -1, -1)], 1)
        n = q.shape[1]
        pos_present = present[..., :2].all(-1)
        vel_present = present[..., 2:4].all(-1)
        relative_position = (attrs[:, None, :, :2] - prior[:, :, None]) / 40
        relative_velocity = (attrs[:, None, :, 2:4] - velocity[:, :, None]) / 10
        relative_position = relative_position * pos_present[:, None, :, None]
        relative_velocity = relative_velocity * vel_present[:, None, :, None]
        geometry = torch.cat(
            [
                relative_position,
                relative_velocity,
                attrs[:, None, :, 7:8].expand(-1, n, -1, -1),
                pos_present[:, None, :, None].expand(-1, n, -1, -1),
                vel_present[:, None, :, None].expand(-1, n, -1, -1),
            ],
            -1,
        )
        cr, rs = self.radar_attention(q, tokens, geometry, mask)
        fmap = self.image_encoder(images)
        h, w = fmap.shape[-2:]
        yy, xx = torch.meshgrid(
            (torch.arange(h, device=images.device) + 0.5) / h,
            (torch.arange(w, device=images.device) + 0.5) / w,
            indexing="ij",
        )
        xy = torch.stack([xx, yy], -1).reshape(-1, 2)
        vision = fmap.flatten(2).transpose(1, 2) + self.image_position(xy)[None]
        uv, uv_valid = project(
            prior, frame.get("homography", images.new_full((b, 3, 3), float("nan")))
        )
        delta = xy[None, None] - uv[:, :, None]
        vg = torch.cat(
            [delta * uv_valid[..., None, None], uv_valid[..., None, None].expand(-1, -1, h * w, 1)],
            -1,
        )
        spatial_bias = -4 * delta.square().sum(-1) * uv_valid[..., None]
        cv, vs = self.visual_attention(
            q,
            vision,
            vg,
            torch.ones(b, h * w, dtype=torch.bool, device=images.device),
            spatial_bias,
        )
        support = torch.stack([rs, vs, uv_valid.float()], -1)
        u = self.fusion(torch.cat([q, cv, cr, support], -1))
        valid = torch.cat(
            [state.valid, torch.ones(b, self.births, dtype=torch.bool, device=images.device)], 1
        )
        rg = torch.cat(
            [
                (prior[:, None] - prior[:, :, None]) / 40,
                (velocity[:, None] - velocity[:, :, None]) / 10,
            ],
            -1,
        )
        z = u + self.relation(u, u, rg, valid)[0] if self.relations else u
        joined = torch.cat([state.memory, z[:, : self.slots]], -1)
        candidate = self.candidate(joined)
        gate = self.gate(torch.cat([joined, support[:, : self.slots]], -1)).sigmoid()
        memory = torch.cat(
            [blend_memory(state.memory, candidate, gate), self.birth_memory(z[:, self.slots :])], 1
        )
        features = torch.cat([z, memory], -1)
        return dict(
            memory=memory,
            position=prior + self.position_head(features),
            velocity=self.velocity_head(features),
            logits=self.existence_head(features).squeeze(-1),
            support=support,
            valid=valid,
            gate=gate,
        )
