"""Resolve bilateral detector conflicts and refit under perspective on the native skeleton."""

import numpy as np
import torch

from ..body import BENDS, GNM_JOINTS, exp, fit, log, projection
from ..feet import FOOT, bounded


def observations(points, whole, scale):
    """Combine ViTPose probabilities with RTMW SimCC peaks, preserving uncertainty at occlusions."""
    p = np.array(points, dtype=np.float32, copy=True)
    w = whole[5:17]
    q = w[:, :2].copy()
    a = np.clip((p[:, 2] - 0.20) / 0.65, 0, 1)
    b = np.clip((w[:, 2] - 1.45) / 3.65, 0, 1)
    # A bilateral swap is strong evidence only if both knees match the opposite side.
    knees = p[8:10, :2]
    direct = np.linalg.norm(knees - q[8:10], axis=1)
    reverse = np.linalg.norm(knees[::-1] - q[8:10], axis=1)
    conflict = direct.min() > 0.085 * scale and reverse.max() < 0.38 * direct.min() and b[8:10].min() > 0.54
    if conflict:
        if a[8:10].min() < 0.7 and b[8:10].mean() > a[8:10].mean():
            p[8:10] = p[8:10][::-1]
            a[8:10] = a[8:10][::-1]
        else:
            q[8:10] = q[8:10][::-1]
            b[8:10] = b[8:10][::-1]
    err = np.linalg.norm(p[:, :2] - q, axis=1) / scale
    # Prefer the confident peak over an average of two distant limbs.
    mix = 0.78 * b * b / (a * a + 0.78 * b * b + 1e-6)
    mix = np.where(err > 0.07, np.where(b > a + 0.18, 1.0, 0.0), mix)
    out = p.copy()
    out[:, :2] += mix[:, None] * (q - p[:, :2])
    out[:, 2] = np.maximum(out[:, 2], 0.9 * b)
    feet = whole[17:23].reshape(2, 3, 3)
    heel = feet[:, 2, :2]
    toe = feet[:, :2, :2].mean(1)
    tip = heel + 0.19 * (toe - heel) + 0.09 * (out[8:10, :2] - heel)
    reach = np.linalg.norm(toe - heel, axis=1) / scale
    evidence = np.clip((np.minimum(feet[:, 2, 2], feet[:, :2, 2].mean(1)) - 1.8) / 2.5, 0, 1)
    evidence *= (reach > 0.035) & (reach < 0.24)
    # Reject a foot measurement associated with the other ankle.
    gap = np.linalg.norm(tip - out[10:, :2], axis=1) / scale
    if conflict and (evidence > 0.45).any():
        # Compare the original ankle peaks *before* weak observations collapse into the same point.
        raw = p[10:]
        match = np.linalg.norm(tip - raw[:, :2], axis=1)
        other = np.linalg.norm(tip - raw[::-1, :2], axis=1)
        if ((match - other) * evidence).sum() > 0.02 * scale * evidence.sum():
            out[10:] = raw[::-1]
            gap = other / scale
            out[10:, 2] = np.maximum(out[10:, 2], 0.48)
    trust = evidence * (gap < 0.135)
    weight = trust * np.where(out[10:, 2] < 0.6, 0.75, 0.26)
    out[10:, :2] += weight[:, None] * (tip - out[10:, :2])
    out[10:, 2] = np.maximum(out[10:, 2], 0.83 * trust)
    return out, bool(conflict)


@torch.no_grad()
def adjust(rig, first, points, whole, size, box, *, overlay=False):
    """Keep the learned solution among the candidates. Only retry ambiguous or inaccurate fits."""
    scale = max(float(max(box[2:])), 1.0)
    obs, conflict = observations(points, whole, scale)
    tensor = rig.eye.new_tensor
    measured = tensor(obs)[None]
    joints = first["camera_joints"]
    sizes = tensor(size)[None]
    uv = projection(joints, first["cam_t"], first["focal"], sizes * 0.5)
    reliability = measured[..., 2].clamp(0, 1)
    residual = (uv - measured[..., :2]).norm(dim=-1) * reliability / scale
    # The 3-D prior was trained against optical markers, which can be offset from
    # image keypoints. In pose mode only intervene for gross lower-body errors.
    separation = (joints[:, 10] - joints[:, 11]).norm()
    retry = residual.max() > 0.019 if overlay else residual[:, 8:].max() > 0.065
    if not conflict and not retry and separation > (0.105 if overlay else 0.08):
        return
    z = first["coefficients"]
    bind = rig.bind(z)
    init = exp((rig.g.bone_orient @ first["rotations"][..., None]).squeeze(-1))
    seeds = [init]
    if conflict or residual[:, 8:].max() > 0.047:
        for hip, knee in [(-1.37, 1.73), (-0.36, 0.75), (-1.75, 2.16)]:
            seated = init.clone()
            angles = seated.new_zeros(1, 4, 3)
            angles[..., 0] = seated.new_tensor([hip, hip, knee, knee])
            seated[:, [60, 56, 61, 57]] = exp(angles)
            seeds.append(seated)
    n = len(seeds)

    def repeat(x):
        return x.expand(n, *x.shape[1:])

    local, pos, cam, _, xy = fit(
        rig,
        repeat(bind),
        rig.global_rot(torch.cat(seeds)),
        repeat(measured),
        repeat(sizes),
        repeat(tensor(box)[None]),
        steps=28,
        prior=0.014,
        depth=0.075 if conflict else (0.17 if overlay else 0.45),
    )
    local = torch.cat([init, local])
    xyz = torch.cat([joints, pos[:, GNM_JOINTS]])
    cam = torch.cat([first["cam_t"], cam])
    xy = torch.cat([uv, xy])
    error = (xy - measured[..., :2]).norm(dim=-1) / scale
    repro = ((error * reliability).square()).sum(1)
    knee = log(local[:, [61, 57]])
    hinge = knee[..., 1:].square().sum((1, 2)) + torch.relu(-knee[..., 0]).square().sum(1)
    step = log(local[:, BENDS] @ init[:, BENDS].mT).square().sum((1, 2))
    cost = repro + 0.0013 * hinge + (0.000038 if conflict else 0.00014) * step
    best = cost.argmin().item()
    selected = local[best : best + 1].clone()
    camera = cam[best : best + 1]
    # When the detections were swapped and the shoes project close together, the
    # clearer ankle is a weak cue to depth ordering. Never use it on an ordinary stride.
    order = 0
    if (
        conflict
        and np.linalg.norm(obs[10, :2] - obs[11, :2]) < 0.13 * scale
        and abs(obs[10, 2] - obs[11, 2]) > 0.18
    ):
        order = float(np.sign(obs[10, 2] - obs[11, 2]))
    if order or (xyz[best, 10] - xyz[best, 11]).norm() < 0.105:
        selected = separate(rig, selected, bind, measured, camera, first["focal"], sizes, scale, order)
    selected[:, FOOT] = bounded(rig.eye, selected[:, FOOT])
    updated = rig.positions(bind, rig.global_rot(selected)) * rig.cv
    first.update(
        camera_joints=updated[:, GNM_JOINTS],
        cam_t=camera,
        rotations=(rig.g.bone_orient.mT @ log(selected)[..., None]).squeeze(-1),
    )


@torch.enable_grad()
def separate(rig, local, bind, obs, cam, focal, size, scale, order):
    """Compare both depth orders for overlapping shins without changing any bone lengths."""
    hips, knees, ankles = [60, 56], [61, 57], [62, 58]
    frame = rig.global_rot(local)
    root = rig.positions(bind, frame)[:, hips]
    upper = (bind[:, knees] - bind[:, hips])[..., None]
    lower = (bind[:, ankles] - bind[:, knees])[..., None]
    bend = log(local[:, knees])
    turn = local.new_zeros(2, 2, 4)
    turn[:, :, 0] = local.new_tensor([[0.16, -0.16], [-0.16, 0.16]])
    turn.requires_grad_(True)
    opt = torch.optim.Adam([turn], lr=0.049)
    sample = local.new_tensor([0.0, 0.25, 0.5, 0.75, 1.0])[None, None, :, None]
    radius = local.new_tensor([0.057, 0.053, 0.049, 0.049, 0.057])

    def values():
        swivel = exp(turn[:, :, :3])
        thigh = frame[:, hips] @ swivel
        knee = root + (thigh @ upper).squeeze(-1)
        hinge = exp(torch.cat([bend[..., :1] + turn[..., 3:], 0.35 * bend[..., 1:].expand(2, -1, -1)], -1))
        foot = knee + (thigh @ hinge @ lower).squeeze(-1)
        chain = torch.cat([knee, foot], 1) * rig.cv
        err = (projection(chain, cam, focal, size * 0.5) - obs[:, 8:, :2]) / scale
        repro = (err.square().sum(-1) * obs[:, 8:, 2].clamp(0.25, 1)).sum(1)
        shins = knee[:, :, None] + sample * (foot - knee)[:, :, None]
        dist = (shins[:, 0, :, None] - shins[:, 1, None, :]).norm(dim=-1)
        overlap = torch.relu(radius[:, None] + radius[None, :] - dist)
        score = repro + 0.004 * turn.square().sum((1, 2)) + 1.8 * overlap.square().sum((1, 2))
        if order:
            score = score + 0.25 * torch.relu(0.12 + order * (chain[:, 2, 2] - chain[:, 3, 2])).square()
        return score, swivel, hinge

    for i in range(50):
        opt.param_groups[0]["lr"] = 0.045 * (1 - i / 52)
        opt.zero_grad(set_to_none=True)
        values()[0].sum().backward()
        opt.step()
    with torch.no_grad():
        score, swivel, hinge = values()
        i = score.argmin()
        out = local.clone()
        out[:, hips] = local[:, hips] @ swivel[i]
        out[:, knees] = hinge[i]
        return out
