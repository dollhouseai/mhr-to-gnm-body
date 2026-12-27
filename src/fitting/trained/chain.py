"""Adapt shared skeletal proportions and orient the two-view body prior."""

import torch

from ..body import BENDS, GNM_JOINTS, exp, log
from ..stereo import Chain, solve


def proportions(x):
    """Seven symmetric lengths. Only the training loss has access to marker positions."""
    spine = (x[..., :2, :] - x[..., 6:8, :]).mean(-2).norm(dim=-1)
    a = x[..., (0, 6, 0, 1, 2, 3, 6, 7, 8, 9), :]
    b = x[..., (1, 7, 2, 3, 4, 5, 8, 9, 10, 11), :]
    l = (a - b).norm(dim=-1)
    return torch.cat([l[..., :2], (l[..., 2::2] + l[..., 3::2]) * 0.5, spine[..., None]], -1)


class MotionChain(Chain):
    def __init__(self, rig):
        super().__init__(rig)
        rest = rig.base.cpu()
        mix = rig.basis.cpu().view(169, 64, 3)
        # Linearized least-squares inverse of the seven symmetric body lengths.
        plus = rest[GNM_JOINTS] + 0.1 * mix[:61, GNM_JOINTS]
        minus = rest[GNM_JOINTS] - 0.1 * mix[:61, GNM_JOINTS]
        slope = (proportions(plus) - proportions(minus)) / 0.2
        w = torch.linalg.solve(slope.T @ slope + 0.005**2 * torch.eye(7), slope.T)
        self.register_buffer("length_map", torch.nn.functional.pad(w, (0, 108)))

    def identity(self, z, x, y):
        # One set of proportions per track. The only inputs are RGB estimates.
        base = z.median(1).values
        change = (proportions(y) - proportions(x)).mean(1)
        step = change @ self.length_map
        return base + 2.5 * torch.tanh(step / 2.5)

    def solve(self, z, axes, goal, steps=3):
        n, t = goal.shape[:2]
        a = axes.flatten(0, 1)
        bones = self.edges(z).repeat_interleave(t, dim=0)
        target = goal.flatten(0, 1)
        vec = self.vectors(bones, a)
        for i in range(steps):
            # A global rotation changes only the edges belonging to that parent.
            # Use the derivative of the *centred* chain for the 36 x 42 system.
            x, y, h = (self.lever @ vec).reshape(len(a), 12, len(BENDS), 3).unbind(-1)
            zero = torch.zeros_like(x)
            jac = torch.stack([zero, h, -y, -h, zero, x, y, -x, zero], -1)
            jac = jac.view(len(a), 12, len(BENDS), 3, 3).transpose(2, 3).reshape(len(a), 36, -1)
            J = jac * self.mobility
            rhs = (target - self.path @ vec).reshape(len(a), 36, 1)
            lhs = J @ jac.mT + (0.044 if i == 0 else 0.032) ** 2 * self.eye
            correction = (J.mT @ torch.linalg.solve_ex(lhs, rhs).result).view(len(a), -1, 3)
            correction = correction * (0.39 / correction.norm(dim=-1, keepdim=True).clamp_min(0.39))
            a = exp(correction) @ a
            vec = self.vectors(bones, a)
        result = (self.path @ vec).view(n, t, 12, 3)
        return result, a.reshape_as(axes)

    @torch.no_grad()
    def initialize(self, rig, first, coefficients, goal, camera_rotation, target):
        """Match a shared body to V7 targets, then solve the full track in world axes."""
        g = rig.g
        cvrot = camera_rotation.T * rig.cv
        initial = first["camera_joints"]
        initial = initial - initial[:, 6:8].mean(1, keepdim=True)
        rotation = first["rotations"].clone()

        def axes():
            return rig.global_rot(exp((g.bone_orient @ rotation[..., None]).squeeze(-1)))

        def update(r):
            local = rig.local_rot(r)
            rotation[:, BENDS] = (g.bone_orient[BENDS].mT @ log(local[:, BENDS])[..., None]).squeeze(-1)

        raw = coefficients[None]
        candidate = self.identity(raw, initial[None], target[None])
        identity, _ = rig.guard.project(torch.lerp(raw.median(1).values, candidate, 1.25))
        r = axes()
        start = (r[:, BENDS] * rig.cv[:, None])[None]
        _, oriented = self.solve(identity, start, target[None])
        r[:, BENDS] = oriented[0] * rig.cv[:, None]
        update(r)
        r = axes()
        z, world, _ = solve(self, rig, identity, cvrot @ r[:, BENDS], goal)
        r[:, BENDS] = cvrot.T @ world
        update(r)
        return z.expand(len(goal), -1), rotation
