"""Two calibrated views, robust triangulation and one identity per twelve-frame track."""

import cv2
import numpy as np
import torch
from torch import nn

from .body import BENDS, GNM_JOINTS, exp, log


def centered(x):
    return x - x[..., 6:8, :].mean(-2, keepdims=True)


def camera_rays(uv, K, D):
    """Raw distorted pixels -> unit bearings in local camera coordinates."""
    shape = uv.shape[:-1]
    if (
        uv.shape[-1] != 2
        or K.shape != (3, 3)
        or min(K[0, 0], K[1, 1]) <= 0
        or not all(np.isfinite(v).all() for v in (uv, K, D))
    ):
        raise ValueError("Invalid pixel coordinates or calibration")
    u = cv2.undistortPoints(np.asarray(uv, dtype=float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    ray = np.c_[u, np.ones(len(u))].reshape(*shape, 3)
    return ray / np.linalg.norm(ray, axis=-1, keepdims=True)


def rotate_to_ray(x, uv, size, K, D):
    """Correct the viewing direction from the default pinhole to the measured ray."""
    mid = uv[:, 6:8].mean(1)
    a = np.column_stack([mid - size * 0.5, np.linalg.norm(size, axis=1)])
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = camera_rays(mid, K, D)
    v = np.cross(a, b)[:, None]
    t = np.cross(v, x)
    return x + t + np.cross(v, t) / (1 + (a * b).sum(-1)[:, None, None]).clip(0.01)


def ray_geometry(uv, R, T, K, D, confidence):
    """Use R and T with X_camera = R X_world + T. All distances are in metres."""
    if (
        uv.ndim != 4
        or uv.shape[-2:] != (12, 2)
        or confidence.shape != uv.shape[:-1]
        or not np.isfinite(confidence).all()
    ):
        raise ValueError("Expected matching observations and scores for twelve joints")
    n = len(uv)
    if (
        R.shape != (n, 3, 3)
        or T.shape != (n, 3)
        or not np.allclose(R @ R.swapaxes(1, 2), np.eye(3), atol=1e-5)
        or not np.allclose(np.linalg.det(R), 1.0)
    ):
        raise ValueError("Invalid camera extrinsics")
    C = -np.einsum("ci,cij->cj", T, R)
    if not np.isfinite(C).all() or (n > 1 and np.linalg.norm(C - C[0], axis=1).max() < 0.01):
        raise ValueError("Invalid camera centres")
    q = np.stack([camera_rays(p, k, d) for p, k, d in zip(uv, K, D, strict=True)])
    rays = np.einsum("ctji,cik->ctjk", q, R)
    M = np.eye(3) - rays[..., None] * rays[..., None, :]
    weights = np.clip(confidence / 0.75, 0.12, 1.0) ** 2
    return C, M, weights


def translate(relative, C, M, weights):
    """Robust translation of an estimated pose, constrained by one or more RGB views."""
    w = weights
    b = (M @ (C[:, None, None] - relative[None])[..., None])[..., 0]
    for _ in range(4):
        A = (M * w[..., None, None]).sum((0, 2))
        rhs = (b * w[..., None]).sum((0, 2))
        root = np.linalg.solve(A + 1e-8 * np.eye(3), rhs[..., None])[..., 0]
        e = np.linalg.norm((M @ root[None, :, None, :, None])[..., 0] - b, axis=-1)
        w = weights / np.sqrt(1 + (e / 0.05) ** 2)
    return relative + root[:, None]


def stereo(x, uv, confidence, R, T, K, D, size):
    """Robust joint triangulation plus a shared 3D prior. No ground truth inputs."""
    if len(x) != 2 or x.shape != (*uv.shape[:-1], 3) or not np.isfinite(x).all():
        raise ValueError("Expected two synchronized poses")
    C, M, w = ray_geometry(uv, R, T, K, D, confidence)
    corrected = np.stack([rotate_to_ray(*args) for args in zip(x, uv, size, K, D, strict=True)])
    world = np.einsum("ctji,cik->ctjk", corrected, R)
    P = R.transpose(0, 2, 1) @ np.diag([1.0, 1.0, 0.38]) @ R
    mean = np.einsum("ctji,cik->tjk", world, P) @ np.linalg.inv(P.sum(0))
    prior = translate(centered(mean), C, M, w)
    # Downweight disagreements with each ray. A weak pose prior resolves
    # occlusions and near-parallel rays without pinning the root to a label.
    wr = w
    for _ in range(5):
        A = wr[..., None, None] * M
        b = (A @ C[:, None, None, :, None]).sum(0)[..., 0]
        joint = np.linalg.solve(A.sum(0) + 0.13 * np.eye(3), (b + 0.13 * prior)[..., None])[..., 0]
        e = np.linalg.norm((M @ (joint[None] - C[:, None, None])[..., None])[..., 0], axis=-1)
        wr = w / np.sqrt(1 + (e / 0.04) ** 2)
    return joint


def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)


def unit(x, eps=0.01):
    return x / norm(x).clip(eps)


def smooth(x, lam=1.6):
    """Second-difference penalty with free endpoints. Never cross the clip boundary."""
    D = np.diff(np.eye(12), 2, axis=0)
    mat = np.linalg.inv(np.eye(12) + lam * D.T @ D)
    return (mat @ x.reshape(-1, 12, int(np.prod(x.shape[1:])))).reshape(x.shape)


def stereo_inputs(d):
    v = d["points"].astype(float)
    q = d["whole"]
    if v.shape[1:] != (2, 12, 3) or q.shape != (len(v), 2, 60, 3) or len(v) % 12:
        raise ValueError("Invalid RGB observations")
    # RTMW emits SimCC peaks. Their numerical scale is different from the ViTPose heatmaps.
    w = ((q[:, :, :12, 2:] - 1.6) / 4).clip(0.02, 1)
    a = ((v[..., 2:] - 0.25) / 0.65).clip(0.02, 1)
    mix = 0.85 * w / (a + 0.85 * w)
    p = v[..., :2] + mix * (q[:, :, :12, :2] - v[..., :2])
    conf = ((a + w) * 0.45).clip(0.1, 0.95)
    bodies = []
    extras = []
    for start in range(0, len(v), 12):
        sl = slice(start, start + 12)
        R, T, K, D = [d[k][start] for k in ("R", "T", "K", "D")]
        if any(not np.allclose(d[k][sl], d[k][start]) for k in ("R", "T", "K", "D")):
            raise ValueError("Moving cameras")
        body = stereo(
            d["camera_joints"][sl].swapaxes(0, 1),
            p[sl].swapaxes(0, 1),
            conf[sl, ..., 0].swapaxes(0, 1),
            R,
            T,
            K,
            D,
            d["size"][sl].swapaxes(0, 1),
        )
        bodies.append(body)
        ext = q[sl, :, 12:]
        rays = np.stack([camera_rays(ext[:, j, :, :2], K[j], D[j]) @ R[j] for j in range(2)])
        C = -np.einsum("ij,ijk->ik", T, R)
        M = (np.eye(3) - rays[..., None] * rays[..., None, :]) * (
            (ext[..., 2].swapaxes(0, 1) - 1.2) / 3.5
        ).clip(0.05, 1)[..., None, None] ** 2
        anchor = body[:, [10] * 3 + [11] * 3 + [4] * 21 + [5] * 21]
        eps = 0.012
        point = np.linalg.solve(
            M.sum(0) + eps * np.eye(3), (M @ C[:, None, None, :, None]).sum(0) + eps * anchor[..., None]
        )[..., 0]
        extras.append(anchor + unit(point - anchor, 0.32) * 0.32)
    return (
        smooth(np.concatenate(bodies), 0.85),
        smooth(np.concatenate(extras), 1.8),
        np.concatenate([p, conf], axis=-1),
    )


class Chain(nn.Module):
    def __init__(self, rig):
        super().__init__()
        rest = rig.base
        mix = rig.basis.view(169, 64, 3)
        parents = rig.parents
        # The path matrix accumulates global edge vectors to each scored
        # joint. Center it on the moving midpoint of the two native hips.
        children = [i for i in range(1, 64) if parents[i] in BENDS]
        parent = [parents[i] for i in children]
        owner = [BENDS.index(i) for i in parent]
        path = torch.zeros(len(GNM_JOINTS), len(children))
        for row, j in enumerate(GNM_JOINTS):
            while j > 0:
                path[row, children.index(j)] = 1
                j = parents[j]
        path = path - path[6:8].mean(0, keepdim=True)
        self.register_buffer("owner", torch.tensor(owner))
        self.register_buffer("path", path)
        grouping = torch.eye(len(BENDS))[owner].T
        self.register_buffer("lever", (path[:, None, :] * grouping).flatten(0, 1))
        self.register_buffer("base", rest[children] - rest[parent])
        self.register_buffer("offset", (mix[:, children] - mix[:, parent]).flatten(1))
        self.register_buffer("eye", torch.eye(36))
        self.register_buffer(
            "mobility",
            torch.tensor(
                [0.52, 0.69, 0.69, 0.80, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            ).repeat_interleave(3),
        )

    def edges(self, z):
        return self.base + (z @ self.offset).reshape(*z.shape[:-1], -1, 3)

    def vectors(self, bones, axes):
        return (axes.index_select(-3, self.owner) @ bones[..., None]).squeeze(-1)

    def forward(self, z, axes):
        return self.path @ self.vectors(self.edges(z), axes)


def jacobians(chain, z, r):
    """Derivatives for the per-frame rotations and the shared skeletal coefficients."""
    vec = chain.vectors(chain.edges(z), r)
    x, y, h = (chain.lever @ vec).view(len(r), 12, len(BENDS), 3).unbind(-1)
    zero = torch.zeros_like(x)
    a = torch.stack([zero, h, -y, -h, zero, x, y, -x, zero], -1)
    J = a.view(len(r), 12, len(BENDS), 3, 3).transpose(2, 3).reshape(len(r), 12, 3, -1)
    J = J - J.mean(1, keepdim=True)
    rotated = r.index_select(1, chain.owner) @ chain.offset[:61].T.reshape(-1, 3, 61)
    H = torch.einsum("je,necs->njcs", chain.path, rotated)
    H = H - H.mean(1, keepdim=True)
    return chain.path @ vec, J.flatten(1, 2), H.flatten(1, 2)


@torch.no_grad()
def solve(chain, rig, z0, axes, goal, length=12, prior=0.024, rot=0.045):
    """Schur elimination of local pose corrections leaves a 61-variable system per track."""
    if length < 1 or not len(goal) or len(goal) % length:
        raise ValueError("Incomplete track")
    n = len(goal) // length
    if (
        goal.shape != (n * length, 12, 3)
        or axes.shape != (n * length, len(BENDS), 3, 3)
        or z0.shape != (n, 169)
    ):
        raise ValueError("Expected one identity per track and global rotations per frame")
    if not all(torch.isfinite(x).all() for x in (goal, axes, z0)):
        raise ValueError("Invalid body or target")
    z = z0.clone()
    r = axes.clone()
    center = goal.mean(1, keepdim=True)
    goal0 = goal - center
    eye = torch.eye(61, device=z.device)
    for step in range(8):
        p, J, H = jacobians(chain, z.repeat_interleave(length, 0), r)
        y = (goal0 - (p - p.mean(1, keepdim=True))).flatten(1).unsqueeze(-1)
        angular = log(axes @ r.mT).flatten(1).unsqueeze(-1)
        pull = 0.45 * angular
        K = J * chain.mobility
        damping = rot if step < 3 else 0.63 * rot
        lhs = K @ J.mT + damping**2 * chain.eye
        rhs = torch.cat([y - J @ pull, H], -1)
        solution = torch.linalg.solve(lhs, rhs)
        if step < 5:

            def pool(t):
                return t.reshape(n, length, *t.shape[1:]).mean(1)

            system = pool(H.mT @ solution) * damping**2
            A = system[:, :, 1:] + prior**2 * eye
            b = system[:, :, :1] + prior**2 * (z0[:, :61] - z[:, :61])[..., None]
            dz = torch.linalg.solve(A, b).squeeze(-1)
            znew = z.clone()
            dev = (z[:, :61] + dz - z0[:, :61]).clamp(-1.0, 1.0)
            dev *= 2.8 / dev.norm(dim=-1, keepdim=True).clamp_min(2.8)
            znew[:, :61] = z0[:, :61] + dev
            if step == 4:
                znew = rig.guard.constrain(z0, znew)
            dz = (znew[:, :61] - z[:, :61]).repeat_interleave(length, 0)
            z = znew
            residual = solution[:, :, :1] - solution[:, :, 1:] @ dz[..., None]
        else:
            residual = solution[:, :, :1]
        dr = (pull + K.mT @ residual).view(len(r), -1, 3)
        dr *= 0.16 / dr.norm(dim=-1, keepdim=True).clamp_min(0.16)
        r = exp(dr) @ r
    pos = chain(z.repeat_interleave(length, 0), r)
    diff = goal - pos
    offset = diff.mean(1, keepdim=True)
    for _ in range(3):
        w = torch.rsqrt(0.04**2 + (diff - offset).square().sum(-1, keepdim=True))
        offset = (diff * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
    if not all(torch.isfinite(x).all() for x in (z, r, pos, offset)):
        raise ValueError("Non-finite solve")
    return z, r, pos + offset


def start(rig, chain, d, target):
    g = rig.g
    cvrot = d["R"][:, 0].mT * rig.cv
    z0 = d["refit_coefficients"][::12]
    aa = d["refit_rotations"]
    original = cvrot[:, None] @ rig.global_rot(exp((g.bone_orient @ aa[..., None]).squeeze(-1)))
    z, axes, prior = solve(chain, rig, z0, original[:, BENDS], target, prior=0.032, rot=0.040)
    r = original.clone()
    r[:, BENDS] = axes
    for bone in range(1, 64):
        if bone not in BENDS:
            parent = rig.parents[bone]
            r[:, bone] = r[:, parent] @ original[:, parent].mT @ original[:, bone]
    return z, r, prior, cvrot
