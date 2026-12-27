"""Parent-relative ankle fitting with separate toe, heel and support constraints."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .body import GNM_JOINTS, exp, log
from .surface import (
    FOOT,
    diff,
    fixed_joints,
    local_angles,
    outside_mask,
    positions,
    projection,
    pseudo,
    sampled_skin,
    world_axes,
)

TOE = [63, 59]
MIN_FOOT_PEAK = 1.35


LOWER = [60, 56, 61, 57]


def foot_points(g):
    # The first three slots correspond to WholeBody big toe, little toe and heel.
    # Next are six sole points, with the two heel points last.
    xyz = np.array(
        [
            [0.172, 0.013, 0.145],
            [0.226, 0.012, 0.102],
            [0.173, 0.020, -0.102],
            [0.173, 0.002, 0.125],
            [0.21, 0.002, 0.111],
            [0.164, 0.001, 0.071],
            [0.22, 0.001, 0.068],
            [0.159, 0.001, -0.073],
            [0.192, 0.001, -0.073],
        ]
    )
    v = g.tmpl_v.detach().cpu().numpy()
    left = np.flatnonzero(g.vg["skin_exterior"] & (v[:, 1] < 0.069) & (v[:, 0] > 0.09))
    _, idx = np.unique(np.round(v[left] / 0.017), axis=0, return_index=True)
    sel = left[idx]
    points = np.concatenate([xyz, v[sel]])

    ix = cKDTree(v).query(np.stack([points, points * [-1, 1, 1]]))[1]
    return torch.as_tensor(ix, device=g.tmpl_v.device)


def leg_basis(rig):
    P, _ = fixed_joints(rig, [*range(57), 60])
    return P.to(rig.basis)


def axes_from_rays(d, r, prob):
    marks = d["ext"][:, :6].reshape(-1, 2, 3, 3)
    line = marks[:, :, :2].mean(2) - marks[:, :, 2]
    # Correct the slightly asymmetric neutral foot instead of treating its local Z as a toe ray.
    yaw = line.new_tensor([-0.101, 0.101])
    heading = torch.atan2(line[..., 0], line[..., 2]) + yaw
    existing = torch.atan2(r[:, FOOT, 0, 2], r[:, FOOT, 2, 2])
    confidence = ((line[..., [0, 2]].norm(dim=-1) - 0.035) / 0.1).clamp(0.0, 1.0)
    delta = heading - existing
    heading = existing + confidence * torch.atan2(delta.sin(), delta.cos())
    pitch = -torch.atan2(line[..., 1], line[..., [0, 2]].norm(dim=-1).clamp_min(0.01))
    flat = prob.amin(-1)
    return heading, pitch.clamp(-1.35, 1.35) * (1 - flat), marks


def frame(heading, pitch, roll):
    a = torch.zeros_like(heading)

    def stack(x, y, z):
        return torch.stack([x, y, z], -1)

    return exp(stack(a, heading, a)) @ exp(stack(pitch, a, a)) @ exp(stack(a, a, roll))


def decompose(r):
    # Intrinsic Y-X-Z in the *parent frame*, independent of the native PCA bone bases.
    x = torch.atan2(-r[..., 1, 2], r[..., 1, :2].norm(dim=-1).clamp_min(1.0e-6))
    y = torch.atan2(r[..., 0, 2], r[..., 2, 2])
    z = torch.atan2(r[..., 1, 0], r[..., 1, 1])
    return y, x, z


def bounded(shin, foot):
    y, x, z = decompose(shin.mT @ foot)
    return shin @ frame(y.clamp(-0.37, 0.37), x.clamp(-0.66, 0.89), z.clamp(-0.31, 0.31))


def hinge_loss(upper, shin, foot, *, temporal=True):
    y, x, z = decompose(shin.mT @ foot)
    # Penalize twist and lateral flexion before applying the hard guard at export.
    cost = 13 * y.square() + 23 * z.square() + 0.85 * x.square()
    cost = cost + 230 * (
        F.relu(y.abs() - 0.24).square()
        + F.relu(z.abs() - 0.19).square()
        + F.relu(x - 0.7).square()
        + F.relu(-0.52 - x).square()
    )
    relative = upper.mT @ shin
    knee = log(relative)
    hinge = (
        69 * knee[..., 1].square()
        + 102 * knee[..., 2].square()
        + 170 * F.relu(-knee[..., 0] - 0.03).square()
    )
    hinge = hinge + 500 * F.relu(knee[..., 1:].abs() - 0.10).square().sum(-1)
    if not temporal:
        return cost.mean() + hinge.mean()
    ankle = log(shin.mT @ foot)
    snap = F.relu(diff(ankle).norm(dim=-1) - 0.15).square().mean()
    return cost.mean() + hinge.mean() + 125 * snap


def motion_targets(d, joints):
    """Fuse knee and ankle observations without crossing track boundaries."""
    n = len(joints)
    # During fast motion, spatial smoothing can leave a stale joint many pixels behind.
    # Let agreeing 2D detectors override that prior on a limb-by-limb basis.
    joint_obs = d["obs"][:, :, 8:12]
    xy = joint_obs[..., :2]
    gap = (d["points"][:, :, 8:12, :2] - d["whole"][:, :, 8:12, :2]).norm(dim=-1)
    trusted = joint_obs[..., 2].clamp(0.05, 1) / (1 + (gap / 12.0) ** 2)
    vel = diff(xy).norm(dim=-1)
    speed = torch.maximum(torch.cat([vel[:, :1], vel], 1), torch.cat([vel, vel[:, -1:]], 1)).flatten(0, 1)
    init_uv = projection(joints[:, 8:], d["R"], d["T"], d["K"], d["D"])
    disagreement = (xy - init_uv).norm(dim=-1)
    fast = ((speed - 8.0) / 14.0).clamp(0.0, 1.0) * ((disagreement - 7) / 9).clamp(0.0, 1.0)
    speed3d = fast[:, :, 2:].amax(1)
    # An occluded ankle can jump to the torso for a single view. Use adjacent
    # detections inside the same clip to break a disagreement between the two sensors.
    fast_clip = F.max_pool1d(speed3d.view(-1, 12, 2).mT, 3, 1, 1).mT.reshape(n, 2)
    burst = (fast_clip * ((speed3d + fast_clip - 0.65) / 0.35).clamp(0.0, 1.0))[:, None].repeat(1, 2, 2)
    track = xy.reshape(-1, 12, 2, 4, 2)
    # Near a reversal the other view can distinguish the slow end of a kick
    # from the fast approach. Interpolate by image travel in that other view.
    travel = (track[:, 1:] - track[:, :-1]).norm(dim=-1, keepdim=True).flip(2) + 3.0
    mid = torch.lerp(track[:, :-2], track[:, 2:], travel[:, :-1] / (travel[:, 1:] + travel[:, :-1]))
    anchor = torch.cat([track[:, :1], mid, track[:, -1:]], 1).reshape_as(xy)
    first = d["points"][:, :, 8:12, :2]
    second = d["whole"][:, :, 8:12, :2]
    best = torch.where(
        ((first - anchor).norm(dim=-1) < (second - anchor).norm(dim=-1))[..., None], first, second
    )
    switch = (burst > 0.6) & (gap > 20) & ((best - anchor).norm(dim=-1) < 42)
    xy = torch.where(switch[..., None], best, xy)
    trusted = torch.where(switch, 0.34, trusted)
    fast = torch.maximum(fast, burst * 0.59)
    speed3d = torch.maximum(speed3d, burst[:, 0, 2:] * 0.88)
    return xy, trusted, fast, speed3d


def foot_landmark_loss(uv, obs, score):
    """Match projected toe and heel positions as well as toe-to-heel vectors."""
    n, c = uv.shape[:2]
    e = uv[:, :, :, :3] - obs[..., :2].reshape(n, c, 2, 3, 2)
    rel = e[:, :, :, :2] - e[:, :, :, 2:]
    absolute = (pseudo(e.flatten(2, 3), 5) * score).mean()
    return absolute + 0.55 * (pseudo(rel, 4) * score.reshape(n, c, 2, 3)[:, :, :, :2]).mean()


def articulate(d, out, rig, grounded=True, steps=98, *, paired=False):
    g = rig.g
    cam, r0 = world_axes(d, out, rig)
    prob = out["contact"]
    flat = prob.amin(-1)
    yaw0, pitch0, marks = axes_from_rays(d, r0, prob)
    n = len(r0)
    z = out["coefficients"][::12]
    ix = foot_points(g)
    # Keep the whole leg silhouette supported when moving a low ankle changes a knee.
    leg_ids = torch.where(
        (g.tmpl_v[:, 1] > 0.076)
        & (g.tmpl_v[:, 1] < 0.75)
        & torch.as_tensor(g.vg["skin_exterior"], device=z.device)
    )[0][::9]
    sampled_ids = torch.cat([ix.flatten(), leg_ids])
    base = g.bind_pose(g.build_identity_batch(*z.split([61, 100, 8], -1)))[0][:, sampled_ids]
    weights = g.rig_weights[:, sampled_ids].mT.contiguous()
    vb = g.skel_map @ g.v_id_basis[g.idx_skel][:, sampled_ids].flatten(1)
    P = leg_basis(rig)

    def free(*args):
        return z.new_zeros(*args, requires_grad=True)

    foot = free(n, 2, 4)
    leg = free(n, 4, 3)
    twist = free(n, 4)
    # Local shin orientation remains defined when a high kick points the toes vertically.
    ref = frame(yaw0, pitch0, torch.zeros_like(pitch0))
    base_shin = r0[:, [61, 57]]
    local0 = base_shin.mT @ ref
    angle0 = log(local0)
    blend = (1 - flat) * ((angle0.norm(dim=-1) - 0.75) / 0.65).clamp(0, 1)
    slip = log(ref.mT @ bounded(base_shin, ref))
    init = ref @ exp(blend[..., None] * slip)
    prop = free(len(z), 61)
    opt = torch.optim.Adam([foot, leg, prop, twist], lr=0.057)
    cal = [d[k] for k in ("R", "T", "K", "D")]
    obs = d["whole"][:, :, 12:18]
    xy, trusted, fast, speed3d = motion_targets(d, out["joints"])
    score = ((obs[..., 2] - MIN_FOOT_PEAK) / 3.65).clamp(0.0, 1.0).square()
    sdf = d["sdf"]
    edge = d["edge"]
    contact = prob[:, :, [0, 0, 0, 0, 1, 1]]
    support = contact.view(-1, 12, 2, 6)
    pair = torch.minimum(support[:, 1:], support[:, :-1])
    indices = torch.as_tensor(LOWER + FOOT + TOE, device=z.device)

    def shape():
        delta = (1.55 * prop.tanh()) @ P if grounded else torch.zeros_like(prop)
        return torch.cat([z[:, :61] + delta, z[:, 61:]], 1), delta

    def evaluate(z1, final=False):
        bind = rig.bind(z1).repeat_interleave(12, 0)
        turn = foot.tanh()
        yaw = yaw0 + 0.86 * turn[..., 0]
        pitch = pitch0 + (0.78 - 0.64 * flat) * turn[..., 1]
        roll = (0.43 - 0.32 * flat) * turn[..., 2]
        swing = frame(yaw, pitch, roll) @ ref.mT @ init
        freedom = 0.28 + 0.89 * speed3d.repeat(1, 2)[..., None]
        change = freedom * leg.tanh() if grounded else torch.zeros_like(leg)
        # Rotate around actual bone vectors, so twist cannot displace a knee or ankle.
        axis = F.normalize(bind[:, LOWER] - bind[:, [61, 57, 62, 58]], dim=-1)
        legs = exp(change) @ r0[:, LOWER] @ exp(axis * twist[..., None])
        if final:
            swing = bounded(legs[:, 2:], swing)
        hinge = hinge_loss(legs[:, :2], legs[:, 2:], swing)
        # Use local toe flex only on heel-off, and leave the toe neutral during flight.
        # A toe bends up when the heel lifts. Its independent sideways axes are locked.
        bend = -0.85 * F.relu(pitch) * prob[..., 0] + 0.17 * turn[..., 3]
        local = torch.stack([bend, 0 * bend, bend * bend.new_tensor([-0.10, 0.10])], -1)
        toes = swing @ exp(local)
        r = r0.index_copy(1, indices, torch.cat([legs, swing, toes], 1))
        q = positions(rig, bind, r, out["center"])
        return bind, r, q, change, roll, pitch, bend, hinge

    for step in range(steps):
        opt.param_groups[0]["lr"] = 0.058 * (0.06 + 0.94 * np.cos(np.pi / 2 * step / steps) ** 2)
        opt.zero_grad(set_to_none=True)
        z1, delta = shape()
        bind, r, q, change, roll, pitch, bend, hinge = evaluate(z1)
        rest = base + (delta @ vb).reshape_as(base)
        cloud = sampled_skin(g, bind, rest.repeat_interleave(12, 0), q, r, weights)
        surf = cloud[:, : ix.numel()].reshape(n, 2, -1, 3)
        legs = projection(cloud[:, ix.numel() :], *cal).flatten(0, 1)
        legloss = outside_mask(sdf, legs, 0.5)
        uv = projection(surf.flatten(1, 2), *cal).reshape(n, 2, 2, -1, 2)
        image = foot_landmark_loss(uv, obs, score)
        proj = uv[:, :, :, 9:].flatten(2, 3).flatten(0, 1)
        spill = outside_mask(sdf, proj, 0.35)
        if step % 4 == 0:
            with torch.no_grad():
                nearest, idx = torch.cdist(edge[..., :2], proj).min(-1)
                close = (nearest < 7.0).float() * edge[..., 2]
        gap = proj.gather(1, idx[..., None].expand(-1, -1, 2)) - edge[..., :2]
        cover = (pseudo(gap, 4) * close).sum() / close.sum().clamp_min(1)
        sole = surf[:, :, 3:9]
        h = 100 * sole[..., 1]
        floor = (contact * (h - (0.34 if paired else 0.75)).square()).mean() + 3.1 * F.relu(-h).square().mean()
        slide = (pair * diff(100 * sole).square().sum(-1)).mean()
        dev = 100 * (q[:, GNM_JOINTS[8:]] - out["joints"][:, 8:])
        repro = projection(q[:, GNM_JOINTS[8:]], *cal)
        limb = (pseudo(repro - xy, 9) * trusted * (0.035 + fast * 30.0)).mean()
        prior = (
            (pseudo(dev, 5) * (1 - 0.81 * speed3d.repeat(1, 2))).mean()
            + 0.051 * delta.square().sum(-1).mean()
            + 55 * change.square().mean()
        )
        # Align the actual toe directions even when a camera loses the shoes.
        v = (surf[:, :, :2] - surf[:, :, 2:3]) - (marks[:, :, :2] - marks[:, :, 2:3])
        ray = pseudo(100 * v, 5).mean()
        motion = diff(r[:, FOOT]).square().mean() + 0.5 * diff(change).square().mean()
        tilt = (roll.square() * (1 + 3 * flat) + flat * pitch.square() * 2).mean()
        loss = (
            0.42 * image
            + 0.24 * ray
            + 1.1 * spill
            + 0.44 * cover
            + 26 * tilt
            + 125 * motion
            + 7 * bend.square().mean()
        )
        if grounded:
            loss = (
                loss
                + limb
                + 4 * legloss
                + 6.6 * floor
                + 1.2 * slide
                + (1.55 if paired else 0.74) * prior
                + 0.26 * diff(dev, 2).square().mean()
            )
        loss = loss + hinge + 1.8 * twist.square().mean() + 14 * diff(twist).square().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        z1, _ = shape()
        final = rig.guard.constrain(z, z1) if grounded else z
        bind, r, q, *_ = evaluate(final, True)
        aa = out["rotations"].clone()
        aa[:, indices] = local_angles(rig, cam, r)[:, indices]
        return {
            **out,
            "coefficients": final.repeat_interleave(12, 0),
            "rotations": aa,
            "joints": q[:, GNM_JOINTS],
        }


def photo_feet(d, out, rig, steps=72):
    """Infer shank twist and ankle angles from a single camera without assuming a floor."""
    cam, base = world_axes(d, out, rig)
    g = rig.g
    z = out["coefficients"]
    n = len(z)
    rest, bind = g.bind_pose(g.build_identity_batch(*z.split((61, 100, 8), -1)))
    ids = foot_points(g).flatten()
    rest = rest[:, ids]
    weights = g.rig_weights[:, ids].mT.contiguous()
    axis = F.normalize(bind[:, LOWER] - bind[:, [61, 57, 62, 58]], dim=-1)
    obs = d["whole"][:, :, 12:18]
    confidence = ((obs[..., 2] - MIN_FOOT_PEAK) / 3.65).clamp(0, 1).square()
    indices = torch.as_tensor(LOWER + FOOT + TOE, device=z.device)
    cal = [d[k] for k in ("R", "T", "K", "D")]
    twist = z.new_zeros((n, 4), requires_grad=True)
    ankle = z.new_zeros((n, 2, 3), requires_grad=True)
    opt = torch.optim.Adam([twist, ankle], lr=0.08)

    def pose(final=False):
        legs = base[:, LOWER] @ exp(axis * twist[..., None])
        shins = legs[:, 2:]
        feet = shins @ frame(*ankle.unbind(-1))
        if final:
            feet = bounded(shins, feet)
        # A single view provides too little evidence to articulate the toes independently.
        rot = base.index_copy(1, indices, torch.cat([legs, feet, feet], dim=1))
        return rot, legs, feet

    for i in range(steps):
        opt.param_groups[0]["lr"] = 0.085 * (0.07 + 0.93 * np.cos(np.pi * i / (2 * steps)) ** 2)
        opt.zero_grad(set_to_none=True)
        rot, legs, feet = pose()
        p = positions(rig, bind, rot, out["center"])
        skin = sampled_skin(g, bind, rest, p, rot, weights)
        uv = projection(skin, *cal).reshape(n, 1, 2, -1, 2)
        limb = hinge_loss(legs[:, :2], legs[:, 2:], feet, temporal=False)
        image = foot_landmark_loss(uv, obs, confidence)
        spill = outside_mask(d["sdf"], uv[:, 0, :, 9:].flatten(1, 2), 0.4)
        loss = limb + 1.6 * twist.square().mean() + 0.42 * image + 0.65 * spill
        loss.backward()
        opt.step()
    with torch.no_grad():
        rot = pose(True)[0]
        angles = out["rotations"].clone()
        angles[:, indices] = local_angles(rig, cam, rot)[:, indices]
        return {**out, "rotations": angles}
