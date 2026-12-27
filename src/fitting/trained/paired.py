"""Paired camera features built solely from the RGB priors and calibration."""

import numpy as np

from ..stereo import camera_rays, centered, smooth, unit
from .calibration import apply, features
from .weights import load_weights


def intersect(d, pixels, prior):
    """Triangulate with a weak depth prior and bound the effect of unmatched rays."""
    points = []
    for start in range(0, len(pixels), 12):
        s = slice(start, start + 12)
        R, T, K, D = [d[k][start] for k in ("R", "T", "K", "D")]
        rays = np.stack([camera_rays(pixels[s, c], K[c], D[c]) @ R[c] for c in range(2)])
        P = np.eye(3) - rays[..., None] * rays[..., None, :]
        C = -np.einsum("ci,cij->cj", T, R)
        b = (P @ C[:, None, None, :, None]).sum(0)
        points.append(np.linalg.solve(P.sum(0) + 0.01 * np.eye(3), b + 0.01 * prior[s, ..., None])[..., 0])
    return np.concatenate(points)


def paired_features(d):
    g = features(d)
    body = g["body"]
    n = len(body)

    a = intersect(d, d["points"][..., :2], body)
    b = intersect(d, d["whole"][:, :, :12, :2], body)
    mean = 0.5 * (a + b)
    near = smooth(mean, 0.35)
    delta = smooth(b - a, 0.65)
    xyz = np.einsum("ncji,ncik->ncjk", centered(d["xyz"]), d["R"]).mean(1)
    first = np.einsum("ncji,ncik->ncjk", centered(d["camera_joints"]), d["R"]).mean(1)
    axis = body[:, 0:1] - body[:, 1:2]
    vertical = np.zeros_like(axis)
    vertical[..., 1] = 1
    facing = unit(np.cross(vertical, axis))
    torso = body[:, 0:2].mean(1, keepdims=True) - body[:, 6:8].mean(1, keepdims=True)
    sides = np.tile([1.0, -1.0], 6)[None, :, None]
    fwd = np.broadcast_to(facing, body.shape)
    up = np.broadcast_to(vertical, body.shape)
    limb = body - body[:, [2, 3, 4, 5, 2, 3, 8, 9, 10, 11, 8, 9]]
    opposite = body[:, np.arange(12) ^ 1]
    hand = g["ext"][:, 6:].reshape(n, 2, 21, 3)
    wrist = hand[:, :, 0] - body[:, 4:6]
    feet = g["ext"][:, :6].reshape(n, 2, 3, 3)
    heel = feet[:, :, 2] - body[:, 10:12]
    wristheel = np.concatenate([wrist] * 3 + [heel] * 3, axis=1)
    diff = near - body
    # Distinguish detector disagreement, temporal lag and the effect of the 3-D prior.
    fields = [
        unit(diff, 0.043) * 0.95,
        unit(delta, 0.080) * 0.6,
        unit(mean - near, 0.055) * 0.65,
        unit(smooth(xyz, 0.6) - centered(body), 0.14) * 0.4,
        unit(smooth(first, 0.6) - centered(body), 0.14) * 0.4,
        unit(centered(diff), 0.047) * 0.65,
        unit(wristheel, 0.085) * 0.65,
        np.cross(fwd, unit(limb)) * sides * 0.43,
        np.cross(unit(limb), up) * sides * 0.4,
        np.cross(unit(limb), unit(body - opposite)) * sides * 0.4,
        unit((body - opposite) - sides * axis, 0.45) * 0.4,
        np.broadcast_to(unit(torso - 0.50 * vertical, 0.24), body.shape) * 0.4,
    ]
    more = np.stack(fields, -1).reshape(n, 6, 2, 3, -1)
    g["features"] = np.concatenate([g["features"], more], -1)
    return g


def support_targets(pose):
    """Distribute the expected shoe clearance over the chain before fitting the mesh."""
    result = pose.copy()
    lift = np.clip(0.071 - pose[:, 10:12, 1], 0, 0.085)
    result[:, 6:8, 1] += 0.24 * smooth(lift.mean(1, keepdims=True), 3)
    result[:, 8:10, 1] += 0.10 * lift
    result[:, 10:12, 1] += 0.57 * lift
    return result


class PairedCalibration:
    """Direct camera-pair inference without the single-view V7 motion correction."""

    def __init__(self, weights, exclude=None):
        if exclude is not None and (
            not isinstance(exclude, (int, np.integer)) or exclude not in range(100, 105)
        ):
            raise ValueError("Paired calibration supports excluded participants 100 through 104")
        params = load_weights(weights, "stereo/paired.safetensors")
        key = "all" if exclude is None else f"exclude_{exclude}"
        self.weight = params[key].numpy()
        if self.weight.shape != (2, 6, 32, 1) or not np.isfinite(self.weight).all():
            raise ValueError("Invalid paired calibration weights")

    def targets(self, data, layout):
        if layout not in ("mads15", "mads19"):
            raise ValueError("Expected mads15 or mads19")
        g = paired_features(data)
        labels = np.full(len(g["body"]), int(layout[-2:]))
        data.update(ext=g["ext"], obs=g["obs"], targets=support_targets(apply(g, labels, self.weight)))
