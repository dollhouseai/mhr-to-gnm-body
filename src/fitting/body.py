"""Native rig, perspective initialization and damped inverse kinematics."""

import numpy as np
import torch
import torch.nn.functional as F

from ..gnm_body_torch import GNMBodyV4Torch
from ..gnm_body_torch import axis_angle_to_rotmat as exp
from ..gnm_body_torch import rotmat_to_axis_angle as log


class MeshGuard:
    """Constrain identity using signed triangle area and edge stretch at rest."""

    def __init__(self, g, correspondence):
        self.g = g
        with np.load(correspondence) as f:
            idx = f["gnm_v_idx"]
        mask = torch.zeros(g.num_verts, dtype=torch.bool, device=g.tmpl_v.device)
        mask[idx] = True
        self.faces = g.faces_t[mask[g.faces_t].all(-1)]
        ref, g2 = self.geometry(g.tmpl_v[None])
        self.ref = ref / ref.square().sum(-1, keepdim=True).clamp_min(1e-25)
        self.edge = g2.clamp_min(1e-16)

    def geometry(self, v):
        a, b, c = v[:, self.faces].unbind(2)
        u, w = b - a, c - a
        e = torch.stack([u.square().sum(-1), w.square().sum(-1), (u - w).square().sum(-1)], -1)
        return torch.linalg.cross(u, w), e

    def violations(self, z):
        identity = self.g.build_identity_batch(*z.split((61, 100, 8), dim=-1))
        v, _ = self.g.bind_pose(identity)
        normals, edges = self.geometry(v)
        area = (normals * self.ref).sum(-1)
        stretch = edges / self.edge
        fail = (area < 0.06) | (stretch < 0.28**2).any(-1) | (stretch > 2.5**2).any(-1)
        return torch.stack([(area <= 0).sum(1), fail.sum(1)], dim=-1)

    @torch.no_grad()
    def project(self, z):
        if not torch.isfinite(z).all():
            raise ValueError("Invalid body coefficients")
        parts = []
        scales = []
        for chunk in z.split(12):
            scale = torch.ones_like(chunk[:, :1])
            pending = torch.arange(len(chunk), device=z.device)
            # Move the native coefficients towards the neutral template until
            # every protected triangle meets the bound. Validate the actual result.
            for fraction in (1.0, 0.97, 0.92, 0.84, 0.70, 0.50, 0.25, 0.0):
                scale[pending] = fraction
                invalid = self.violations(chunk[pending] * fraction)[:, 1] > 0
                pending = pending[invalid]
                if not len(pending):
                    break
            if len(pending):
                raise ValueError("Invalid reference template")
            parts.append(chunk * scale)
            scales.append(scale)
        return torch.cat(parts), torch.cat(scales)

    @torch.no_grad()
    def constrain(self, initial, proposed):
        """Shrink a proposed update along its own direction until it passes the rest-mesh check."""
        out = initial.clone()
        for block in torch.arange(len(out), device=out.device).split(8):
            for fraction in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0):
                z = torch.lerp(initial[block], proposed[block], fraction)
                good = self.violations(z)[:, 1] == 0
                out[block[good]] = z[good]
                block = block[~good]
                if not len(block):
                    break
            if len(block):
                raise ValueError("Unsafe starting identity")
        return out


GNM_JOINTS = [33, 9, 34, 10, 35, 11, 60, 56, 61, 57, 62, 58]


BENDS = [0, 1, 2, 3, 8, 9, 10, 32, 33, 34, 56, 57, 60, 61]


@torch.no_grad()
def native_mesh(g, params):
    """Reconstruct one consistent identity, including the face, for inference and audits."""
    ident = g.build_identity_batch(
        *params["coefficients"].split([61, 100, 8], dim=-1), id_face=params.get("face_id")
    )
    vb, jb = g.bind_pose(ident)
    translation = -jb[:, 0]
    verts, joints = g.forward_batch(vb, jb, params["rotations"], translation, params.get("expression"))
    return dict(gnm_body_identity=ident, translation=translation, joints_posed=joints, verts_posed=verts)


class Rig:
    def __init__(self, static_npz, correspondence, device):
        self.g = g = GNMBodyV4Torch(static_npz, torch.device(device))
        self.guard = MeshGuard(g, correspondence)
        self.parents = [max(i, 0) for i in g.joint_parents]
        self.base = g.tmpl_j
        self.basis = torch.cat(
            [
                torch.einsum("ij,jvc->ivc", g.skel_map, g.j_id_basis[g.idx_skel]),
                g.j_id_basis[g.idx_body],
                g.j_id_basis[g.idx_hand],
            ]
        ).flatten(1)
        anc = torch.eye(64, device=device)
        for i in range(1, 64):
            anc[i] += anc[self.parents[i]]
        self.anc = anc
        self.eye = torch.eye(3, device=device)
        self.cv = self.eye.new_tensor([1, -1, -1])

    def bind(self, z):
        return self.base + (z @ self.basis).reshape(-1, 64, 3)

    def global_rot(self, L):
        out = [L[:, 0]]
        for i in range(1, 64):
            out.append(out[self.parents[i]] @ L[:, i])
        return torch.stack(out, 1)

    def local_rot(self, R):
        return torch.cat([R[:, :1], R[:, self.parents[1:]].mT @ R[:, 1:]], 1)

    def positions(self, j, R):
        diff = j - j[:, self.parents]
        return self.anc @ (R[:, self.parents] @ diff[..., None]).squeeze(-1)


def projection(points, cam, focal, center):
    xyz = points + cam[:, None]
    q = xyz[:, :, :2] / xyz[:, :, 2:].clamp_min(0.1)
    return center[:, None] + focal[:, None] * q


def solve_camera(p, xy, w, focal, center, dim):
    # Full-perspective weighted linear initialization from the 12 2D rays.
    ray = (xy - center[:, None]) / focal[:, None]
    I = torch.eye(2, device=p.device).expand(len(p), 12, -1, -1)
    A = torch.cat([I, -ray[..., None]], -1)
    b = ray * p[:, :, 2:] - p[:, :, :2]
    A = (w[..., None] * A).flatten(1, 2)
    rhs = (w * b).flatten(1)
    H = A.mT @ A + 1e-7 * torch.eye(3, device=p.device)
    tr = torch.linalg.solve(H, A.mT @ rhs[..., None]).squeeze(-1)
    # Avoid invalid initial depth for a degenerate or heavily occluded crop.
    z = tr[:, 2:].clamp(min=(0.52 * focal / dim).clamp_min(0.9), max=5.0 * focal / dim)
    offset = (w.square() * (b + ray * z[:, None])).sum(1) / w.square().sum(1)
    return torch.cat([offset, z], -1)


def fit(
    rig,
    j,
    R,
    points,
    size,
    box,
    steps=18,
    prior=0.022,
    depth=0.45,
    *,
    depth_hint=None,
    depth_weight=None,
    target_xyz=None,
):
    """Perspective IK with a pose prior. No access to teacher, mesh or ground truth."""
    obs = points[:, :, :2]
    w = ((points[:, :, 2:3] - 0.05) / 0.75).clamp(0.05, 1.0)
    margin = (torch.minimum(obs, size[:, None] - obs) / size[:, None]).amin(2, keepdim=True)
    # A landmark snapped to the image edge or a low-confidence hallucination
    # must not drag a hidden limb forward to match a truncated crop.
    w = w.square() * (margin * 50).clamp(0.05, 1.0) * (points[..., 2:] > 0)
    dim = box[:, 2:].amax(-1, keepdim=True).clamp_min(1.0)
    # The image diagonal supplies a focal estimate when no calibration is available.
    focal, center = size.norm(dim=-1, keepdim=True), size * 0.5
    L = rig.local_rot(R)
    ref = L[:, BENDS].clone()
    P = rig.positions(j, R) * rig.cv
    anchor = P[:, GNM_JOINTS].clone()
    pull = P.new_tensor([0.23, 0.23, 1.0]) * depth
    if target_xyz is not None:
        if depth_hint is not None or depth_weight is not None:
            raise ValueError("Use a single source of joint constraints")
        target = torch.as_tensor(target_xyz, dtype=P.dtype, device=P.device)
        if target.shape != anchor.shape or not torch.isfinite(target).all():
            raise ValueError("Expected 12 finite joint positions in camera coordinates")
        anchor = target - target[:, 6:8].mean(1, keepdim=True) + anchor[:, 6:8].mean(1, keepdim=True)
        pull = P.new_ones(3) * depth
    if depth_hint is not None:
        hint = torch.as_tensor(depth_hint, dtype=P.dtype, device=P.device)
        if hint.shape != anchor.shape[:2] or not torch.isfinite(hint).all():
            raise ValueError("Expected a finite camera-space depth in metres for each of 12 joints")
        anchor[..., 2] = hint - hint[:, 6:8].mean(1, keepdim=True) + anchor[:, 6:8, 2].mean(1, keepdim=True)
    if depth_weight is not None:
        weight = torch.as_tensor(depth_weight, dtype=P.dtype, device=P.device)
        if weight.shape != anchor.shape[:2] or not torch.isfinite(weight).all() or (weight < 0).any():
            raise ValueError("Expected a finite non-negative depth weight per joint")
        pull = pull.expand_as(anchor).clone()
        pull[..., 2] *= weight
    cam = solve_camera(P[:, GNM_JOINTS], obs, w, focal, center, dim)
    anc = rig.anc[GNM_JOINTS][:, BENDS]
    I = rig.eye
    damping = torch.full_like(focal, 0.01)
    stiff = P.new_tensor([0.65, 1.7, 1.7, 1.7, 1.2, 0.8, 0.85, 1.2, 0.8, 0.85, 1.0, 1.0, 1.0, 1.0])
    reg = (stiff * prior).square().repeat_interleave(3)

    def error(p, t, local):
        q = projection(p[:, GNM_JOINTS], t, focal, center)
        residual = torch.cat(
            [((obs - q) * w / dim[:, None]).flatten(1), ((anchor - p[:, GNM_JOINTS]) * pull).flatten(1)], 1
        )
        deviation = log(ref @ local[:, BENDS].mT)
        cost = residual.square().sum(1) + (deviation.flatten(1).square() * reg).sum(1)
        return residual, deviation, cost

    residual, deviation, cost = error(P, cam, L)
    for _ in range(steps):
        X = P[:, GNM_JOINTS] + cam[:, None]
        Z = X[:, :, 2:].clamp_min(0.1)
        J = torch.cat([I[:2, :2].expand(*X.shape[:2], 2, 2), -(X[:, :, :2] / Z)[..., None]], -1)
        J = J * (w * (focal / dim)[:, None] / Z)[..., None]
        a, b, c = ((P[:, None, BENDS] - P[:, GNM_JOINTS, None]) * anc[..., None]).unbind(-1)
        o = torch.zeros_like(a)
        rot = torch.stack([o, -c, b, c, o, -a, -b, a, o], -1).view(*a.shape, 3, 3)
        rot = rot.transpose(2, 3).flatten(-2)
        jac = torch.cat([J, J @ rot], -1).flatten(1, 2)
        joint_jac = F.pad(pull[..., None] * rot, (3, 0)).flatten(1, 2)
        jac = torch.cat([jac, joint_jac], 1)
        parent = R[:, [rig.parents[k] for k in BENDS]].clone()
        parent[:, 0] = I
        parent = rig.cv[:, None] * parent
        H = jac.mT @ jac
        rhs = (jac.mT @ residual[..., None]).squeeze(-1)
        rhs[:, 3:] += reg * (parent @ deviation[..., None]).flatten(1)
        diag = H.diagonal(dim1=1, dim2=2)
        diag[:, 3:] += reg
        diag.add_(damping * diag.clamp_min(0.002) + 1.0e-7)
        inc = torch.linalg.solve(H, rhs[..., None]).squeeze(-1)
        candidate = L.clone()
        dr = inc[:, 3:].reshape(len(j), -1, 3)
        dr *= 0.45 / dr.norm(dim=-1, keepdim=True).clamp_min(0.45)
        candidate[:, BENDS] = exp((parent.mT @ dr[..., None]).squeeze(-1)) @ L[:, BENDS]
        newR = rig.global_rot(candidate)
        newP = rig.positions(j, newR) * rig.cv
        tr = cam + inc[:, :3]
        res, dev, value = error(newP, tr, candidate)
        accept = (value < cost) & ((newP[:, :, 2] + tr[:, None, 2]).amin(1) > 0.1)
        damping = (damping * torch.where(accept[:, None], 0.48, 5.0)).clamp(1e-5, 1e3)

        def pick(old, new, accept=accept):
            return torch.where(accept.view(-1, *([1] * (old.ndim - 1))), new, old)

        L, R, P, cam = pick(L, candidate), pick(R, newR), pick(P, newP), pick(cam, tr)
        residual, deviation, cost = pick(residual, res), pick(deviation, dev), pick(cost, value)
    return L, P, cam, focal, projection(P[:, GNM_JOINTS], cam, focal, center)


def fit_unposed(rig, bind, points, size, box):
    """Compare front, side and back facing hypotheses with straight and flexed knees.

    A strong depth prior at the bind pose pulls seated people upright. A weak one
    lets the solver match the image by folding a knee backwards. Score the whole
    articulated pose before refining the selected shank and foot directions.
    """
    n = len(points)
    yaw = bind.new_tensor([0, 60, -60, 90, -90, 120, -120, 180]).deg2rad().repeat_interleave(2)
    count = len(yaw)
    bent = torch.arange(count, device=bind.device) % 2
    local = bind.new_zeros((n, count, 64, 3))
    local[:, :, 0, 1] = yaw
    local[:, :, [56, 60], 0] = (-0.16 - 1.1 * bent)[:, None]
    local[:, :, [57, 61], 0] = (0.30 + 1.22 * bent)[:, None]
    local[:, :, 9, 2], local[:, :, 33, 2] = 0.32, -0.32
    local[:, :, 10] = bind.new_tensor([-0.42, 0.42, -0.27])
    local[:, :, 34] = bind.new_tensor([-0.42, -0.42, 0.27])
    # Align the projected spine with the observed torso, including reclining poses.
    trunk = points[:, :2, :2].mean(1) - points[:, 6:8, :2].mean(1)
    valid = (points[:, [0, 1, 6, 7], 2].amin(-1) > 0.1) & (trunk.norm(dim=-1) > 5)
    angle = torch.where(valid, torch.atan2(-trunk[:, 0], -trunk[:, 1]), 0.0)
    tilt = torch.zeros_like(bind[:, 0])
    tilt[:, 2] = angle
    seed = exp(local)
    seed[:, :, 0] = exp(tilt)[:, None] @ seed[:, :, 0]
    init = seed.flatten(0, 1)
    L, P, cam, focal, xy = fit(
        rig,
        bind.repeat_interleave(count, 0),
        rig.global_rot(init),
        *(x.repeat_interleave(count, 0) for x in (points, size, box)),
        steps=20,
        prior=0.019,
        depth=0.052,
    )
    a = log(L[:, BENDS])
    knee = a[:, [BENDS.index(57), BENDS.index(61)]]
    deviation = log(init[:, BENDS] @ L[:, BENDS].mT)
    scale = box[:, 2:].amax(-1).clamp_min(1.0)
    uv = xy.reshape(n, count, 12, 2)
    err = ((uv - points[:, None, :, :2]) / scale[:, None, None, None]).square().sum(-1)
    image = (err * points[:, None, :, 2].square()).sum(-1)
    prior = deviation.square().sum((1, 2))
    hinge = knee[..., 1:].square().sum((1, 2)) + torch.relu(-knee[..., 0]).square().sum(-1)
    # Prefer a near-neutral solution only when it fits the observations about equally well.
    cost = image + (0.00022 * prior + 0.0018 * hinge + 0.00006 * a.square().sum((1, 2))).reshape(n, count)
    selected = cost.argmin(-1) + torch.arange(n, device=bind.device) * count
    return tuple(x[selected] for x in (L, P, cam, focal, xy))
