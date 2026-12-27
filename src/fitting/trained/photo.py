"""Frozen ensembles for initial joint rotations, hip-relative XYZ and native body shape."""

import torch
from torch import nn
from torch.nn import functional as F

from .weights import DEFAULT_WEIGHTS, load_weights

SEG_A = [0, 1, 2, 3, 6, 7, 8, 9, 0, 1, 0, 6, 0, 1]


SEG_B = [2, 3, 4, 5, 8, 9, 10, 11, 6, 7, 1, 7, 7, 6]


def inputs(points, feature, size, box):
    # Use only image measurements. Boxes are (x,y,w,h) in pixels.
    center = box[:, :2] + 0.5 * box[:, 2:]
    dim = box[:, 2:].amax(-1, keepdim=True).clamp_min(1.0)
    xy = (points[:, :, :2] - center[:, None]) / dim[..., None]
    conf = points[:, :, 2:3].clamp(0.01, 1.0)
    seg = xy[:, SEG_B] - xy[:, SEG_A]
    f = size.norm(dim=-1, keepdim=True)
    loc = torch.cat([(center - 0.5 * size) / f, box[:, 2:] / dim, dim / f], 1)
    body = torch.cat(
        [
            xy.flatten(1),
            conf.flatten(1),
            seg.flatten(1),
            F.normalize(seg, dim=-1).flatten(1),
            seg.norm(dim=-1),
            loc,
        ],
        1,
    )
    return torch.cat([body, feature], 1)


def ortho(v):
    x = F.normalize(v[..., 0], dim=-1)
    z = F.normalize(torch.linalg.cross(x, v[..., 1]), dim=-1)
    return torch.stack([x, torch.linalg.cross(z, x), z], -1)


class Block(nn.Module):
    def __init__(self, width, p):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(p),
            nn.Linear(width, width),
            nn.Dropout(p),
        )

    def forward(self, x):
        return x + self.block(x)


class Student(nn.Module):
    def __init__(self, dim, width=384, dropout=0.22):
        super().__init__()

        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.register_buffer("z_mean", torch.zeros(169))
        self.register_buffer("z_std", torch.ones(169))
        self.register_buffer("r_mean", torch.zeros(64, 3, 3))
        self.register_buffer("r_std", torch.ones(64, 1, 1))
        self.spatial = nn.Linear(dim - 1024, width)
        self.rgb = nn.Sequential(nn.Dropout(0.4), nn.Linear(1024, width, bias=False))
        self.mlp = nn.Sequential(Block(width, dropout), Block(width, dropout), nn.LayerNorm(width))
        self.out = nn.Linear(width, 64 * 9 + 169)
        with torch.no_grad():
            self.out.weight.mul_(0.2)
            self.out.bias.zero_()

    def forward(self, x):
        x = ((x - self.mean) / self.std).clamp(-5.0, 5.0)
        u = self.spatial(x[:, :-1024]) + 0.36 * self.rgb(x[:, -1024:])
        y = self.out(self.mlp(u))
        return y[:, :169] * self.z_std + self.z_mean, y[:, 169:].reshape(
            -1, 64, 3, 3
        ) * self.r_std + self.r_mean


PARENT = [6, 7, 0, 1, 2, 3, 7, 6, 6, 7, 8, 9]


PAIR = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]


def hip(z):
    return z - z[..., 6:8].mean(-1, keepdim=True)


def geometry(points, size):
    # Estimate focal/distance from projected bone lengths, with a robust
    # quantile to account for severely foreshortened or mistracked limbs.
    u, conf = points.split((2, 1), -1)
    f = size.norm(dim=-1, keepdim=True)
    ray = (u - size[:, None] * 0.5) / f[:, None]
    rel = u - u[:, 6:8].mean(1, keepdim=True)
    seg = u - u[:, PARENT]
    length = seg.norm(dim=-1)
    bone = length.new_tensor([0.51, 0.51, 0.29, 0.29, 0.255, 0.255, 0.19, 0.19, 0.425, 0.425, 0.424, 0.424])
    ppm = (length / bone).sort().values[:, 8:9].clamp_min(1.0)
    xy = rel / ppm[..., None]
    leg = seg / ppm[..., None]
    side = (u - u[:, PAIR]) / ppm[..., None]
    pairwise = xy[:, :, None] - xy[:, None]
    location = (ppm / f).clamp(0.04, 2.0)[:, None].expand(-1, 12, -1)
    angle = F.normalize(seg, dim=-1)
    v = torch.cat(
        [
            xy * 2,
            leg * 4,
            side * 3,
            angle,
            ((length / ppm / bone) - 0.9)[..., None] * 3,
            side.norm(dim=-1, keepdim=True) * 2,
            ray * 4,
            location * 3,
            conf * 3 - 2,
            pairwise.flatten(2) * 1.5,
            pairwise.norm(dim=-1),
        ],
        -1,
    )
    return v.clamp(-4, 4)


class Mixer(nn.Module):
    def __init__(self, width, p):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(width * 2, width),
        )
        self.drop = nn.Dropout(p)

    def forward(self, x):
        n, j, c = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(n, j, 3, 4, c // 4).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, j, c)
        x = x + self.drop(self.out(a))
        return x + self.drop(self.ff(x))


class DepthNet(nn.Module):
    def __init__(self, width=128, layers=3):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, 12, width) * 0.25)
        self.geo = nn.Sequential(nn.Linear(50, width), nn.GELU(), nn.Linear(width, width))
        self.photo = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(0.45), nn.Linear(1024, width, bias=False))
        self.image = nn.Sequential(nn.LayerNorm(1280), nn.Dropout(0.40), nn.Linear(1280, width, bias=False))
        self.global_image = nn.Sequential(
            nn.LayerNorm(1280), nn.Dropout(0.45), nn.Linear(1280, width, bias=False)
        )
        self.register_buffer("rgb_mean", torch.zeros(1, 13, 1280))
        self.register_buffer("rgb_std", torch.ones(1, 13, 1280))
        self.blocks = nn.Sequential(*[Mixer(width, 0.12) for _ in range(layers)])
        self.pred = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 2))
        # A learned symmetric filter with five frames of context. Its output
        # vanishes for constant clips, and a still image never visits this module.
        self.temporal = nn.Sequential(nn.Linear(width * 2 + 3, 64), nn.GELU(), nn.Linear(64, 3))
        nn.init.zeros_(self.temporal[-1].weight)
        nn.init.zeros_(self.temporal[-1].bias)

    def forward(self, geo, photo, tokens):
        x = self.geo(geo) + self.pos
        x = x + 0.23 * self.photo(photo)[:, None]
        t = ((tokens - self.rgb_mean) / self.rgb_std).clamp(-5, 5)
        x = x + 0.40 * self.image(t[:, :12]) + 0.20 * self.global_image(t[:, 12:])
        x = self.blocks(x)
        raw = self.pred(x).float()
        z = hip(raw[..., 0]) * 0.23
        return z


def relative(x):
    return x - x[:, 6:8].mean(1, keepdim=True)


class BodyXYZ(nn.Module):
    def __init__(self, width=160):
        super().__init__()
        self.register_buffer("token_mean", torch.zeros(13, 1280))
        self.register_buffer("token_std", torch.ones(13, 1280))
        self.register_buffer("shape_mean", torch.zeros(169))
        self.register_buffer("shape_std", torch.ones(169))
        self.register_buffer("feat_mean", torch.zeros(1024))
        self.register_buffer("feat_std", torch.ones(1024))
        self.pos = nn.Parameter(torch.randn(1, 12, width) * 0.26)
        self.global_dino = nn.Sequential(nn.Dropout(0.36), nn.Linear(1280, width))
        self.local_dino = nn.Sequential(nn.Dropout(0.31), nn.Linear(1280, width))
        self.vit = nn.Sequential(nn.Dropout(0.53), nn.Linear(1024, width))
        self.geo = nn.Sequential(nn.Linear(50, width), nn.GELU(), nn.Linear(width, width))
        self.layers = nn.Sequential(*[Mixer(width, 0.14) for _ in range(3)])
        self.pose = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 4))
        self.body = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 256), nn.SiLU(), nn.Dropout(0.17), nn.Linear(256, 169)
        )

    def forward(self, p, size, feat, tokens):
        geom = geometry(p, size)
        rgb = ((tokens - self.token_mean) / self.token_std).clamp(-4, 4)
        a = self.global_dino(rgb[:, 12:])
        local = self.local_dino(rgb[:, :12])
        vis = self.vit(((feat - self.feat_mean) / self.feat_std).clamp(-4, 4))
        x = self.geo(geom) + self.pos + 0.42 * local + 0.28 * a + 0.16 * vis[:, None]
        h = self.layers(x)
        code = self.body(h.mean(1) + a[:, 0])
        shape = code * self.shape_std + self.shape_mean
        if shape.shape != (len(p), 169):
            raise RuntimeError("Incorrect identity batch shape")
        raw = self.pose(h)
        # Analytic weak-perspective start and a ray-dependent perspective term.
        z = hip(raw[..., 2]) * 0.24
        scale = torch.exp(0.25 * raw[..., 3:4].clamp(-2, 2))
        xy = geom[..., :2] * 0.5 * scale + geom[..., 10:12] * 0.25 * z[..., None] + raw[..., :2] * 0.075
        return torch.cat([relative(xy), z[..., None]], -1), shape


class PhotoModel(nn.Module):
    """Three independent ensembles. Inputs and outputs have a leading batch dimension."""

    def __init__(self, weights=DEFAULT_WEIGHTS, *, device="cpu"):
        super().__init__()
        self.pose = nn.ModuleList(Student(1135) for _ in range(3))
        self.depth = nn.ModuleList(DepthNet() for _ in range(3))
        self.body = nn.ModuleList(BodyXYZ() for _ in range(3))
        for name, ensemble in self.named_children():
            ensemble.load_state_dict(load_weights(weights, f"photo/{name}.safetensors"), strict=True)
        self.eval().to(device)

    @torch.no_grad()
    def forward(self, points, feature, size, box, tokens):
        """Estimate global GNM rotations, identity coefficients and a camera-space XYZ prior."""
        for name, x, shape in [
            ("points", points, (12, 3)),
            ("feature", feature, (1024,)),
            ("size", size, (2,)),
            ("box", box, (4,)),
            ("tokens", tokens, (13, 1280)),
        ]:
            if x.shape != (len(points), *shape) or not torch.isfinite(x).all():
                raise ValueError(f"Invalid {name}, expected finite (N, {shape}) data")
        if len(points) == 0 or (box[:, 2:] <= 0).any() or (size <= 1).any() or (size != size.round()).any():
            raise ValueError("Expected nonempty images and positive xywh boxes")
        x = inputs(points, feature, size, box)
        axes = ortho(torch.stack([model(x)[1] for model in self.pose]).mean(0))
        geom = geometry(points, size)
        depth = torch.stack([model(geom, feature, tokens) for model in self.depth]).mean(0)
        xyz, coefficients = (
            torch.stack(group).mean(0)
            for group in zip(*(model(points, size, feature, tokens) for model in self.body), strict=True)
        )
        xyz[..., 2] = 0.5 * (xyz[..., 2] + depth)
        return dict(axes=axes, coefficients=coefficients, xyz=xyz)
