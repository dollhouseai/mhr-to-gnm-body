"""Twelve-frame marker regression, with left/right and time-reversal averaging."""

import torch
import torch.nn.functional as F
from torch import nn

from .weights import DEFAULT_WEIGHTS, load_weights

SWAP = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10)


PARENT = (6, 7, 0, 1, 2, 3, 7, 6, 6, 7, 8, 9)


CHILD = (2, 3, 4, 5, 2, 3, 8, 9, 10, 11, 8, 9)


REGIONS = (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)


def centered(x):
    return x - x[..., 6:8, :].mean(-2, keepdim=True)


def flip(x):
    return x[..., SWAP, :] * x.new_tensor([-1, 1, 1])


def geometry_features(x):
    # Orient both the offsets and the input pose in camera axes. Segment
    # directions let the same landmark correction follow moving limbs.
    x = centered(x)

    def unit(v):
        return F.normalize(v, dim=-1, eps=0.01)

    spine = unit(x[:, :2].mean(1))
    pelvis = unit(x[:, 6] - x[:, 7])
    shoulder = unit(x[:, 0] - x[:, 1])
    back = unit(torch.linalg.cross(shoulder, spine))
    forward = unit(torch.linalg.cross(pelvis, spine))
    stance = x[:, 8:] - x[:, (6, 7, 8, 9)]
    low = unit(stance).mean(1)
    global_feat = torch.cat([spine, pelvis, shoulder, back, forward, low], 1)
    p = x - x[:, PARENT]
    local = torch.cat(
        [
            x * 2,
            unit(p),
            unit(x[:, CHILD] - x),
            unit(x - x[:, SWAP]),
            p * 3,
            (p.norm(dim=-1, keepdim=True) - 0.32) * 8,
        ],
        -1,
    )
    return torch.cat([local, global_feat[:, None].expand(-1, 12, -1)], -1)


def image_cues(points, size):
    """Image-relative joints and confidences. No camera matrix or person box is used."""
    uv = centered(points[..., :2])
    # Relative pose scale in pixels, robust to a truncated limb.
    extent = uv.norm(dim=-1).sort().values[:, 9:10].clamp_min(20.0)
    rel = uv / extent[..., None]
    span = (extent / size.float().norm(dim=-1, keepdim=True)).log()
    return torch.cat(
        [rel, (points[..., 2:3] - 0.75) * 3, (span + 1.6).clamp(-1, 1)[:, None].expand(-1, 12, -1)], dim=-1
    )


def shift(x, n):
    i = torch.arange(x.shape[1], device=x.device)
    return x[:, (i + n).clamp(0, x.shape[1] - 1)]


class MotionFilter(nn.Module):
    """Displacement filter. All differences use coordinates within the same track."""

    def __init__(self):
        super().__init__()
        self.analysis = nn.Sequential(nn.Linear(31, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(48 * 4, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, x):
        if x.shape[1] == 1:
            return x
        a, b = (shift(x, i) - x for i in (-1, 1))
        v = torch.cat(
            [a, b, shift(x, -2) - x, shift(x, 2) - x, a + b, (a + b)[:, :, PARENT], (a + b)[:, :, SWAP]],
            dim=-1,
        )
        v = (v / 0.04).clamp(-10, 10)
        motion = torch.cat([v, v.reshape(*v.shape[:-1], 7, 3).norm(dim=-1), x * 2], -1)
        h = self.analysis(motion)
        feat = torch.cat([h, h.mean(2, keepdim=True).expand_as(h), shift(h, -1), shift(h, 1)], -1)
        step = 0.02 * self.fuse(feat)
        # Do not teach the jitter filter a constant change of identity.
        return centered(x + step - step.mean(1, keepdim=True))

    def predict(self, x):
        if x.shape[1] == 1:
            return x
        y = self(torch.cat([x, x.flip(1), flip(x), flip(x.flip(1))]))
        a, b, c, d = y.chunk(4)
        return 0.25 * (a + b.flip(1) + flip(c) + flip(d.flip(1)))


def cues(points, size):
    n, t = points.shape[:2]
    norm = image_cues(points.flatten(0, 1), size.flatten(0, 1)).view(n, t, 12, 4)
    centre = points[:, :, 6:8, :2].mean(2) / size.float()
    # Hip location in the image plus apparent scale. No calibration or subject identifier.
    return torch.cat([norm, ((centre - 0.5) * 4)[:, :, None].expand(-1, -1, 12, -1)], -1)


def mirror(t, u):
    return t[:, :, (*SWAP, 12)], u[:, :, SWAP] * u.new_tensor([-1, 1, 1, 1, -1, 1])


class MotionHead(nn.Module):
    """Separate, equally sized corrections for the two sources of joint estimates."""

    geometry_size = 40

    def __init__(self):
        super().__init__()
        self.register_buffer("region", torch.tensor(REGIONS))
        self.register_buffer("mean", torch.zeros(13, 1280))
        self.register_buffer("std", torch.ones(13, 1280))
        self.pos = nn.Parameter(torch.zeros(6, 3))
        self.linear = nn.Parameter(torch.zeros(6, self.geometry_size, 3))
        self.slot = nn.Parameter(torch.randn(6, 16) * 0.25)
        self.image = nn.Sequential(nn.Linear(1280, 32, bias=False), nn.LayerNorm(32), nn.SiLU())
        self.local = nn.Sequential(
            nn.Linear(self.geometry_size + 16 + 32, 96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.readout = nn.Sequential(nn.Linear(64 * 3, 96), nn.SiLU(), nn.Dropout(0.15), nn.Linear(96, 3))

    def geometry(self, x, u):
        n, s = x.shape[:2]
        geom = geometry_features(x.flatten(0, 1)).view(n, s, 12, 34)
        return torch.cat([geom, u], dim=-1)

    def forward(self, x, t, u):
        n, s = x.shape[:2]
        g = self.geometry(x, u)
        linear = torch.einsum("ntjk,jkc->ntjc", g, self.linear[self.region])
        raw = ((t - self.mean) / self.std).clamp(-3.0, 3.0)
        if self.training:
            # Drop whole channels for a track to avoid artificial inter-frame flicker.
            raw = raw * F.dropout(t.new_ones(n, 1, 1, 1280), 0.6, True)
        img = self.image(raw)
        h = img[:, :, :12] + 0.45 * img[:, :, 12:]
        if self.training:
            h = h * F.dropout(h.new_ones(n, 1, 12, 1), 0.2, True)
        slot = self.slot[self.region].expand(n, s, -1, -1)
        feat = self.local(torch.cat([g, slot, h], dim=-1))
        identity = feat.mean(1, keepdim=True).expand_as(feat)
        frame = feat.mean(2, keepdim=True).expand_as(feat)
        delta = self.readout(torch.cat([feat, identity, frame], dim=-1))
        return centered(x + 0.06 * (linear + self.pos[self.region] + delta))

    def predict(self, x, t, u):
        return (self(x, t, u) + flip(self(flip(x), *mirror(t, u)))) * 0.5


class SpatialHead(MotionHead):
    geometry_size = 52

    def geometry(self, x, u):
        # Predict what the image should look like given the current 3D estimate.
        # u[..., :2] has the same robust scale convention as image_cues().
        # The approximation here is available without camera calibration.
        g = super().geometry(x, u)
        ray = u[..., 4:6] * u.new_tensor([0.20, 0.15])
        plane = x[..., :2] - x[..., 2:] * ray
        extent = plane.norm(dim=-1).sort(-1).values[..., 9:10, None].clamp_min(0.15)
        residual = ((u[..., :2] - plane / extent) * 5).clamp(-2, 2)
        avg = residual.mean(1, keepdim=True).expand_as(residual)
        # Symmetric differences preserve the time reversal symmetry.
        acceleration = ((shift(x, -1) + shift(x, 1) - 2 * x) * 10).clamp(-2, 2)
        motion = ((shift(x, 1) - shift(x, -1)).abs() * 5).clamp(max=2)
        disparity = (shift(residual, -1) + shift(residual, 1) - 2 * residual).clamp(-2, 2)
        return torch.cat([g, residual, avg, acceleration, motion, disparity], -1)


PROTOCOLS = ("rehab", "mads15", "mads19", "pooled")


def directions(x):
    # Anatomical directions tied to the predicted body. Positive lateral means
    # outward on either side. They transform with the subject under rotations.
    def unit(a):
        return F.normalize(a, dim=-1, eps=0.02)

    up = unit(x[..., :2, :].mean(-2) - x[..., 6:8, :].mean(-2))
    left = unit(x[..., 0, :] - x[..., 1, :] + x[..., 6, :] - x[..., 7, :])
    normal = unit(torch.linalg.cross(left, up))
    triad = torch.stack([left, up, normal], -1)
    triad = triad.unsqueeze(-3).expand(*x.shape, 3)
    signs = x.new_tensor([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]] * 6)
    return torch.cat(
        [
            triad * signs[:, None, :],
            unit(x - x[..., PARENT, :])[..., None],
            unit(x[..., CHILD, :] - x)[..., None],
        ],
        -1,
    )


def observed(x, w):
    # Each of six paired joints has its own loadings. w broadcasts over time.
    return centered((directions(x) @ w.repeat_interleave(2, -2).unsqueeze(-1)).squeeze(-1))


def components(x, offsets, code):
    common = observed(x, offsets[3])
    offset = observed(x, offsets[code][:, None])
    return common, offset - common


class MotionModel(nn.Module):
    """Shared marker estimator and motion filter. One batch item represents one view."""

    def __init__(self, weights=DEFAULT_WEIGHTS, *, device="cpu", exclude=None):
        super().__init__()
        if exclude is not None and (type(exclude) is not int or exclude not in range(1, 10)):
            raise ValueError("Expected a REHAB evaluation fold from 1 to 9")
        name = "markers" if exclude is None else f"evaluation/rehab_exclude_{exclude}"
        state = load_weights(weights, f"stereo/{name}.safetensors")
        self.filter = MotionFilter()
        self.heads = nn.ModuleList(SpatialHead() for _ in range(3))
        self.register_buffer("offsets", torch.empty(4, 6, 5))
        self.register_buffer("amount", torch.empty((), dtype=torch.float64))
        self.register_buffer("hint", torch.empty((), dtype=torch.float64))
        self.load_state_dict(state, strict=True)
        self.eval().to(device)

    @torch.no_grad()
    def forward(self, joints, xyz, points, size, tokens, layout):
        """Fuse single-frame observations without crossing person or camera boundaries."""
        if layout not in ("mads15", "mads19"):
            raise ValueError("Expected mads15 or mads19")
        x = torch.lerp(joints, centered(xyz), self.hint.item())
        initial = torch.lerp(x, self.filter.predict(x), 0.8)
        code = torch.full((len(initial),), PROTOCOLS.index(layout), device=x.device)
        common, offset = components(initial, self.offsets, code)
        u = cues(points, size)
        predicted = torch.stack([net.predict(initial, tokens, u) for net in self.heads]).mean(0)
        return predicted + common + self.amount.item() * offset
