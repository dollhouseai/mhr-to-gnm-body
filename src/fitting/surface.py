"""Contour distance fields, sparse native skinning and joint-preserving surface alignment."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..gnm_body_torch import twist_angles_torch
from .body import GNM_JOINTS, exp, log

FOOT = [62, 58]


def silhouette(mask, shoulder, count=168):
    """Positive outside, negative inside. Exclude head contours from the inward pull."""
    binary = (mask >= 128).astype(np.uint8)
    src = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5) - cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    edge = binary - cv2.erode(binary, np.ones((3, 3), np.uint8))
    pts = np.column_stack(np.nonzero(edge))[:, ::-1]
    pts = pts[pts[:, 1] >= shoulder]
    if len(pts) < 12:
        return np.zeros_like(src), np.zeros((count, 3), dtype="f")
    idx = np.linspace(0, len(pts) - 1, count).round().astype(int)
    return src, np.c_[pts[idx], np.ones(count)].astype("f")


def projection(world, R, T, K, D):
    """OpenCV five-coefficient Brown-Conrady camera. Shapes are batch, camera, point."""
    cam = world[:, None] @ R.mT + T[:, :, None]
    uv = cam[..., :2] / cam[..., 2:].clamp_min(0.1)
    rr = uv.square().sum(-1, keepdim=True)
    k1, k2, p1, p2, k3 = D[:, :, None, :].split(1, -1)
    radial = 1 + rr * (k1 + rr * (k2 + rr * k3))
    tangential = torch.cat((p2, p1), -1)
    xy = uv * (radial + 2 * (tangential * uv).sum(-1, keepdim=True)) + rr * tangential
    return xy @ K[:, :, :2, :2].mT + K[:, :, None, :2, 2]


def sample_surface(rig):
    g = rig.g
    v = g.tmpl_v.detach().cpu().numpy()
    use = np.flatnonzero(g.vg["skin_exterior"] & ~g.vg["head"])
    # One sample per occupied cell. Increase density on the hands and feet.
    grid = np.where(((abs(v[use, 0]) > 0.50) | (v[use, 1] < 0.12))[:, None], 0.014, 0.032)
    _, idx = np.unique(np.c_[np.floor(v[use] / grid), grid], axis=0, return_index=True)
    return torch.as_tensor(use[idx], device=g.tmpl_v.device)


def sampled_skin(g, j, v, p, r, weights):
    # The native linear skinning equation evaluated on a sparse set of real vertices.
    drivers = log((r[:, g.joint_parents[1:]].mT @ r[:, 1:])[:, g.driver_idx - 1])
    twist = twist_angles_torch(drivers, g.twist_axes[None]) * g.twist_scales[None]
    extra = r[:, g.followed_idx] @ exp(g.twist_axes[None] * twist[..., None])
    rot = torch.cat([r, extra], 1)[:, g.out_idx]
    offset = torch.cat([p, p[:, g.followed_idx]], 1)[:, g.out_idx] - (
        rot @ j[:, g.ctrl_idx, :, None]
    ).squeeze(-1)
    transform = weights @ torch.cat([rot.flatten(2), offset], -1)
    return (transform[..., :9].view(*v.shape, 3) @ v[..., None]).squeeze(-1) + transform[..., 9:]


def diff(x, order=1):
    return torch.diff(x.reshape(-1, 12, *x.shape[1:]), n=order, dim=1)


def pseudo(x, width):
    return 2 * width**2 * ((1 + x.square().sum(-1) / width**2).sqrt() - 1)


def contacts(ext):
    feet = ext[:, :6].view(-1, 2, 3, 3)
    toe = feet[:, :, :2].mean(2)
    heel = feet[:, :, 2]
    anchors = torch.stack([toe, heel], 2)
    velocity = diff(anchors).norm(dim=-1)
    speed = 0.5 * (torch.cat([velocity[:, :1], velocity], 1) + torch.cat([velocity, velocity[:, -1:]], 1))
    prob = torch.sigmoid((0.052 - anchors[..., 1]) / 0.014) * torch.sigmoid(
        (0.022 - speed.flatten(0, 1)) / 0.006
    )
    return toe - heel, prob


def world_axes(d, out, rig):
    cam = d["R"][:, 0].mT * rig.cv
    aa = (rig.g.bone_orient @ out["rotations"][..., None]).squeeze(-1)
    return cam, cam[:, None] @ rig.global_rot(exp(aa))


def local_angles(rig, cam, r):
    return (rig.g.bone_orient.mT @ log(rig.local_rot(cam.mT[:, None] @ r))[..., None]).squeeze(-1)


def positions(rig, bind, r, center):
    q = rig.positions(bind, r)
    return q - q[:, [60, 56]].mean(1, keepdim=True) + center[:, None]


def fixed_joints(rig, indices):
    """Project skeletal changes onto the null space of selected hip-relative joints."""
    basis = rig.basis[:61].reshape(61, 64, 3).double().cpu()
    basis = basis - basis[:, [56, 60]].mean(1, keepdim=True)
    u, s, _ = torch.linalg.svd(basis[:, indices].flatten(1), full_matrices=False)
    null = u[:, s < 1e-8]
    return null @ null.mT, basis


def outside_mask(sdf, pixels, margin):
    """Robust penalty for sampled vertices outside each foreground mask."""
    extent = sdf.new_tensor([sdf.shape[-1] - 1, sdf.shape[-2] - 1])
    grid = (pixels * 2 / extent - 1)[:, None]
    distances = F.grid_sample(sdf[:, None], grid, padding_mode="border", align_corners=True)[:, 0, 0]
    return pseudo(F.relu(distances - margin)[..., None], 4).mean()


TWIST = [8, 9, 10, 32, 33, 34, 56, 57, 60, 61]


TERMINAL = [11, 35, 58, 62]


def projector(rig):
    # Drop every component that moves a bind joint. SVD runs once per rig in double precision.
    u, s, _ = torch.linalg.svd(rig.basis[:161].double().cpu(), full_matrices=False)
    null = u[:, s < 1.0e-9]
    return (null @ null.mT).to(rig.basis)


def orient(r0, axis, turn, owners):
    twist = axis * (0.48 * turn[:, :10, :1].tanh())
    terminal = turn[:, 10:].tanh() * turn.new_tensor([0.19, 0.19, 0.36, 0.36])[None, :, None]
    rv = torch.cat([torch.zeros_like(terminal[:, :1]), twist, terminal], 1)
    return exp(rv)[:, owners] @ r0, rv


def polish(d, out, rig, samples, P, steps=50, reg=0.025, *, independent=False):
    g = rig.g
    n = len(out["joints"])
    frames = 1 if independent else 12
    z = out["coefficients"][::frames]
    R = d["R"][:, 0].mT * rig.cv
    initial = R[:, None] @ rig.global_rot(exp((g.bone_orient @ out["rotations"][..., None]).squeeze(-1)))
    j = rig.bind(z).repeat_interleave(frames, 0)
    ids = torch.as_tensor(TWIST, device=j.device)
    axis = (initial[:, ids] @ (j[:, ids + 1] - j[:, ids])[..., None]).squeeze(-1)
    axis = F.normalize(axis, dim=-1)
    owners = [0] * 64
    for k, bone in enumerate(TWIST + TERMINAL, 1):
        owners[bone] = k
    for i in range(1, 64):
        if not owners[i] and owners[rig.parents[i]] > len(TWIST):
            owners[i] = owners[rig.parents[i]]
    owners = torch.tensor(owners, device=j.device)
    surface = g.bind_pose(g.build_identity_batch(*z.split([61, 100, 8], dim=-1)))[0][:, samples]
    vb = torch.cat(
        [
            g.skel_map @ g.v_id_basis[g.idx_skel][:, samples].flatten(1),
            g.v_id_basis[g.idx_body][:, samples].flatten(1),
        ]
    )
    weights = g.rig_weights[:, samples].mT.contiguous()
    sdf = d["sdf"][:, None]
    edges = d["edge"]
    anchors = edges[..., :2]
    size = j.new_tensor([sdf.shape[-1] - 1, sdf.shape[-2] - 1])
    shape = torch.zeros_like(z[:, :161], requires_grad=True)
    turn = j.new_zeros((n, 14, 3), requires_grad=True)
    opt = torch.optim.Adam([turn, shape], lr=0.075)
    cal = [d[k] for k in ["R", "T", "K", "D"]]

    def evaluate(bind, turn):
        rot, v = orient(initial, axis, turn, owners)
        pos = rig.positions(bind, rot)
        pos = pos + out["center"][:, None] - pos[:, [60, 56]].mean(1, keepdim=True)
        return rot, pos, v

    for step in range(steps):
        opt.param_groups[0]["lr"] = 0.095 * (0.075 + 0.925 * np.cos(step / steps * np.pi / 2) ** 2)
        opt.zero_grad(set_to_none=True)
        delta = (shape.tanh() * 1.5) @ P
        rest = surface + (delta @ vb).reshape_as(surface)
        rot, pos, v = evaluate(j, turn)
        skin = sampled_skin(g, j, rest.repeat_interleave(frames, 0), pos, rot, weights)
        proj = projection(skin, *cal).flatten(0, 1)
        dist = F.grid_sample(sdf, (proj * 2 / size - 1)[:, None], align_corners=True, padding_mode="border")[
            :, 0, 0
        ]
        if step % 3 == 0:
            with torch.no_grad():
                near = torch.cat(
                    [
                        torch.cdist(a, b).argmin(-1)
                        for a, b in zip(anchors.split(24), proj.split(24), strict=True)
                    ]
                )
        gap = proj.gather(1, near[..., None].expand(-1, -1, 2)) - anchors
        area = (
            4.8 * pseudo(F.relu(dist - 0.4)[..., None], 4).mean() + (pseudo(gap, 4) * edges[..., 2]).mean()
        )
        loss = (
            area
            + reg * delta.square().sum(1).mean()
            + 18 * v.square().mean()
            + (0.0 if independent else 24 * diff(v).square().mean())
        )
        loss.backward()
        opt.step()
    with torch.no_grad():
        candidate = z.clone()
        candidate[:, :161] += (shape.tanh() * 1.5) @ P
        final = rig.guard.constrain(z, candidate).repeat_interleave(frames, 0)
        rot, pos, _ = evaluate(rig.bind(final), turn)
        local = rig.local_rot(R.mT[:, None] @ rot)
        angles = (g.bone_orient.mT @ log(local)[..., None]).squeeze(-1)
        angles[:, 5:8] = 0.0
        joints = pos[:, GNM_JOINTS]
        torch.testing.assert_close(joints, out["joints"], atol=0.00001, rtol=0)
        return {**out, "coefficients": final, "rotations": angles, "joints": joints}


def supported_mask(mask, batch):
    """Require agreement with detected anatomy before letting a foreground object pull on the fit."""
    uv = batch[:, :2].round().astype(int)
    inside = np.all((uv >= 0) & (uv < np.array(mask.shape[::-1])), axis=1)
    if not inside.any():
        return False
    dist = cv2.distanceTransform((mask < 128).astype(np.uint8), cv2.DIST_L2, 5)
    x, y = uv[inside].T
    return (dist[y, x] < 4.0).mean() >= 0.5


def photo_masks(mattes, size, points, face):
    """Pad distance fields by replication to batch unrelated image sizes in one coordinate grid."""
    fields, edges, head_ok = [], [], []
    if len(mattes) != len(size):
        raise ValueError("One mask per photo is required")
    width, height = np.asarray(size, dtype=int).max(axis=0)
    for mask, (w, h), p, f in zip(mattes, size, points, face, strict=True):
        if mask.shape != (h, w) or mask.dtype != np.uint8:
            raise ValueError("Mismatched foreground mask")
        if not supported_mask(mask, p[p[:, 2] > 0.45]):
            mask = np.zeros_like(mask)
        clear = f[:5][f[:5, 2] > 3.7]
        head_ok.append(len(clear) >= 2 and supported_mask(mask, clear))
        field, edge = silhouette(mask, p[:2, 1].mean())
        fields.append(np.pad(field, ((0, int(height - h)), (0, int(width - w))), mode="edge"))
        edges.append(edge)
    return np.stack(fields), np.stack(edges), np.array(head_ok)
