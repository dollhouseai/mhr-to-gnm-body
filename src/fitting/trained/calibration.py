"""Calibrated room and paired optical offsets for the two supported MADS layouts."""

import numpy as np

from ..stereo import centered, norm, stereo, stereo_inputs, unit
from .weights import DEFAULT_WEIGHTS, load_weights


def body_frame(p):
    """Per-frame orthogonal axes from the estimated body. No room origin or subject ID."""
    left = (p[:, 0] - p[:, 1]) + 0.6 * (p[:, 6] - p[:, 7])
    left[:, 1] = 0.0
    norm = np.linalg.norm(left, axis=1, keepdims=True)
    left = np.where(norm < 1.0e-4, [1.0, 0.0, 0.0], left / norm.clip(1.0e-4))
    up = np.broadcast_to([0.0, 1.0, 0.0], left.shape)
    return np.stack([left, up, np.cross(up, left)], axis=-1)


def offset_features(p):
    # Treat right and left in the same anatomical frame. Fit six small
    # regularized regressions, one for each pair of optical landmarks.
    basis = body_frame(p)
    signs = np.array([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]] * 6)
    pos = centered(p) @ basis
    parents = (6, 7, 0, 1, 2, 3, 7, 6, 6, 7, 8, 9)
    direction = pos - pos[:, parents]
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True).clip(0.02)
    ref = np.array(
        [
            [0.18, 0.48, 0],
            [0.24, 0.24, 0],
            [0.26, 0.02, 0],
            [0.09, 0, 0],
            [0.10, -0.39, 0],
            [0.11, -0.78, 0],
        ]
    )
    dp = (pos * signs - np.repeat(ref, 2, axis=0)).clip(-0.6, 0.6)
    bias = np.ones_like(pos[..., :1])
    features = np.concatenate([bias, dp * 0.85, direction * signs * 0.22], axis=-1)
    return features.reshape(len(p), 6, 2, -1), basis, signs


def optical_positions(placed, weight):
    f, b, s = offset_features(placed)
    local = np.einsum("ngsi,gij->ngsj", f, weight).reshape(-1, 12, 3) * s
    return placed + local @ b.swapaxes(1, 2)


def marker_basis(body, ext):
    """Each column is a direction in world coordinates, shared under left-right reflection."""
    n = len(body)
    limb = body.reshape(n, 6, 2, 3)
    sh, el, wr, hip, knee, ank = limb.transpose(1, 0, 2, 3)
    up = np.zeros_like(sh)
    up[..., 1] = 1
    sign = np.array([1.0, -1.0])[None, :, None]
    left = unit((sh[:, 0] - sh[:, 1]) + 0.6 * (hip[:, 0] - hip[:, 1]))[:, None]
    lateral = left * sign
    torso = unit((sh - hip).mean(1, keepdims=True)) + np.zeros_like(sh)
    front = unit(np.cross(torso, left))
    pelvis = unit(np.cross(torso, (hip[:, 0] - hip[:, 1])[:, None]), 0.14)
    feet = ext[:, :6].reshape(n, 2, 3, 3)
    toe = feet[:, :, :2].mean(2)
    foot = unit(toe - feet[:, :, 2], 0.12)
    finger = ext[:, 6:].reshape(n, 2, 21, 3)
    palm = unit(finger[:, :, [5, 9, 13, 17]].mean(2) - finger[:, :, 0], 0.08)
    ua, la, th, calf = map(unit, [el - sh, wr - el, knee - hip, ank - knee])
    # Hinge and long-bone directions help locate an optical marker even under articulation.
    rows = []
    for j in range(6):
        parent = [torso, ua, la, -torso, th, calf][j]
        child = [ua, la, palm, th, calf, foot][j]
        aux = [ua - la, ua - la, ua, calf, th - calf, th][j]
        orientation = [palm, palm, palm, foot, foot, foot][j]
        normal = np.cross(parent, child) * sign
        outward = unit(np.cross(parent, np.cross(child, parent)), 0.5)
        mid = limb[:, j] - hip.mean(1, keepdims=True)
        vel = np.gradient(limb[:, j].reshape(-1, 12, 2, 3), axis=1).reshape(n, 2, 3)
        rows.append(
            np.stack(
                [
                    lateral,
                    up,
                    front,
                    0.60 * torso,
                    0.75 * pelvis,
                    0.8 * parent,
                    0.8 * child,
                    0.60 * unit(aux, 0.55),
                    0.65 * orientation,
                    0.55 * normal,
                    0.45 * outward,
                    0.5 * mid,
                    vel * 3,
                ],
                axis=-1,
            )
        )
    return np.stack(rows, axis=1)


def geometry(d):
    body, ext, obs = stereo_inputs(d)
    return {"body": body, "ext": ext, "obs": obs, "features": marker_basis(body, ext)}


def features(d, extra=1.0):
    g = geometry(d)
    n = len(g["body"])
    sh, el, wr, hp, kn, an = g["body"].reshape(n, 6, 2, 3).transpose(1, 0, 2, 3)
    sole = g["ext"][:, :6].reshape(n, 2, 3, 3)
    hand = g["ext"][:, 6:].reshape(n, 2, 21, 3)
    fingertip = hand[:, :, [8, 12, 16, 20]].mean(2)
    knuckle = hand[:, :, [5, 9, 13, 17]].mean(2)
    side = np.array([1.0, -1.0])[None, :, None]
    up = unit((sh - hp).mean(1, keepdims=True))
    left = unit(sh[:, 0:1] - sh[:, 1:2])
    back = unit(np.cross(up, left))
    horizontal = back.copy()
    horizontal[..., 1] = 0
    horizontal = unit(horizontal)
    turn = unit(np.cross(sole[:, :, :2].mean(2) - sole[:, :, 2], an - kn), 0.045) * side
    # Figure out the front of the knee from motion of the leg and foot instead of the torso alone.
    foot = unit(sole[:, :, :2].mean(2) - sole[:, :, 2], 0.13)
    shin = unit(kn - an)
    kneefront = foot - (foot * shin).sum(-1, keepdims=True) * shin
    palm = unit(knuckle - hand[:, :, 0], 0.07)
    uarm = unit(el - sh)
    fore = unit(wr - el)
    arm_side = unit(np.cross(uarm, fore), 0.55) * side
    bent = unit(np.cross(arm_side, fore), 0.55) * side
    hand_side = unit(hand[:, :, 5] - hand[:, :, 17], 0.055)
    new = []
    for i, joint in enumerate([sh, el, wr, hp, kn, an]):
        across = joint - joint[:, ::-1]
        side_axis = unit(across)
        spread = (norm(across) - [0.34, 0.46, 0.48, 0.21, 0.32, 0.4][i]).clip(-0.09, 0.09) * 5
        local = [arm_side, arm_side, hand_side, foot, kneefront, kneefront][i]
        clock = [uarm, bent, arm_side, side_axis, turn, turn][i]
        mid = [el - sh, wr - el, knuckle - wr, kn - hp, kn - an, sole[:, :, 2] - an][i]
        mid = unit(mid, 0.12) * norm(mid).clip(0, 0.12) / 0.12
        distal = [
            palm,
            hand_side,
            unit(fingertip - wr, 0.14),
            shin,
            unit(hp - kn),
            unit(sole[:, :, 2] - an, 0.09),
        ][i]
        axis = horizontal + np.zeros_like(joint)
        new.append(
            np.stack(
                [
                    axis * 0.55,
                    side_axis * 0.4,
                    local * 0.5,
                    clock * 0.4,
                    distal * 0.5,
                    mid * 0.65,
                    spread * axis * 0.6,
                ],
                -1,
            )
        )
    g["features"] = np.concatenate([g["features"], extra * np.stack(new, axis=1)], axis=-1)
    return g


def apply(g, layout, weights):
    if not np.isin(layout, [15, 19]).all():
        raise ValueError("Unknown optical marker layout")
    full = weights[(layout == 19).astype(int)]
    offset = (g["features"] @ full[:, :, None])[..., 0].reshape(-1, 12, 3)
    return g["body"] + offset


def combine(x, goal, blend=0.24):
    # The V7 GNM prediction supplies an image-based prior for occluded joints.
    return x + blend * (goal - x)


def predict(d, g, w):
    # The network prior is most useful for bilateral hip width. Heel motion is more reliable from the foot ray.
    pose = apply(g, d["layout"], w)
    alpha = np.repeat([0.12, 0.28, 0.17, 0.70, 0.38, 0.06], 2)[None, :, None]
    out = combine(pose, d["goal"], alpha)
    out[:, 6:8] += (0.38 - 0.70) * (d["goal"] - pose)[:, 6:8].mean(1, keepdims=True)
    return out


class Calibration:
    """Room correction for the neural estimate, then paired landmark calibration."""

    def __init__(self, weights=DEFAULT_WEIGHTS):
        data = load_weights(weights, "stereo/calibration.safetensors")
        expected = {
            "pooled": (6, 7, 3),
            "mads15": (6, 7, 3),
            "mads19": (6, 7, 3),
            "weight": (2, 6, 20, 1),
            "extra": (),
        }
        if {k: tuple(v.shape) for k, v in data.items()} != expected:
            raise ValueError("Incorrect marker calibration")
        self.params = {key: x.numpy() for key, x in data.items()}

    def estimate(self, raw, visual, points, size, R, T, K, D, layout):
        initial = stereo(raw, points[..., :2], points[..., 2], R, T, K, D, size)
        predicted = np.einsum("ctji,cik->tjk", visual, R) / 2.0
        shared = self.params["pooled"]
        correction = shared + 0.7 * (self.params[layout] - shared)
        corrected = optical_positions(initial, correction)
        change = predicted - corrected
        return corrected + 0.25 * (change - change.mean(1, keepdims=True))

    def targets(self, data, layout):
        g = features(data, float(self.params["extra"]))
        data["layout"] = np.full(12, int(layout[-2:]))
        data.update(ext=g["ext"], obs=g["obs"], targets=predict(data, g, self.params["weight"]))
