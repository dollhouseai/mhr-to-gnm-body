"""Refine a shared identity against the two silhouettes and articulate the hands."""

import numpy as np
import torch
import torch.nn.functional as F

from ..body import BENDS, GNM_JOINTS, exp, log
from ..stereo import start
from ..surface import FOOT, contacts, diff, projection, pseudo, sampled_skin

PALM = [35, 11]


ACTIVE = list(BENDS) + PALM + FOOT


HAND_JOINTS = [35, *range(36, 56), 11, *range(12, 32)]


def oriented_feet(ext, r):
    v, prob = contacts(ext)
    # Keep pitch during lifts, prefer an upright sole on contact.
    v = v.clone()
    v[..., 1] *= 1 - prob.amin(-1)
    up = v.new_tensor([0.0, 1.0, 0.0]).expand_as(v)
    z = F.normalize(v, dim=-1)
    right = torch.linalg.cross(up, z)
    good = (v.norm(dim=-1) > 0.085) & (right.norm(dim=-1) > 0.15)
    x = F.normalize(right, dim=-1)
    frame = torch.stack([x, torch.linalg.cross(z, x), z], -1)
    yaw = v.new_zeros(2, 3)
    yaw[:, 1] = v.new_tensor([-0.10, 0.10])
    return torch.where(good[..., None, None], frame @ exp(yaw), r[:, FOOT]), prob


def prepare(d, rig, chain, samples):
    g = rig.g
    target = d["targets"]
    z, r, prior, cvrot = start(rig, chain, d, target)
    v, j = g.bind_pose(g.build_identity_batch(*z.split([61, 100, 8], dim=-1)))
    j = j.repeat_interleave(12, dim=0)
    v = v[:, samples].repeat_interleave(12, dim=0)
    # A foot's world orientation is independent of the shank. Preserve the relative toe pose.
    feet, prob = oriented_feet(d["ext"], r)
    r[:, [63, 59]] = feet @ r[:, FOOT].mT @ r[:, [63, 59]]
    r[:, FOOT] = feet
    return z, r, prior, cvrot, target, j, v, prob


FINGERS = [*range(36, 56), *range(12, 32)]


def hand_evidence(whole, body):
    hands = whole[:, :, 18:].reshape(len(whole), 2, 2, 21, 3)
    wrist = body[:, :, 4:6, :2]
    root = hands[:, :, :, 0, :2]
    distance = (wrist - root).norm(dim=-1)
    other = (wrist.flip(2) - root).norm(dim=-1)
    scale = (body[:, :, 0, :2] - body[:, :, 6, :2]).norm(dim=-1).clamp(32, 130)
    # If both hand detectors chose the visible wrist, discard the misassigned one.
    valid = 1 / (1 + (distance / (0.16 * scale[..., None])) ** 4)
    association = torch.sigmoid((other - distance + 3.0) / 2.0)
    w = ((hands[..., 2] - 1.25) / 3.25).clamp(0.0, 1.0).square() * (valid * association)[..., None]
    rel = hands[..., :2] - root[..., None, :]
    tips = rel[:, :, :, [8, 12, 16, 20]].norm(dim=-1)
    knuckles = rel[:, :, :, [5, 9, 13, 17]].norm(dim=-1)
    evidence = w[:, :, :, [8, 12, 16, 20]] * w[:, :, :, [5, 9, 13, 17]].sqrt()
    # Weight views in which the palm is not foreshortened.
    evidence = evidence * (knuckles / (0.11 * scale[..., None, None])).clamp(max=1).square()
    aperture = (tips / knuckles.clamp_min(2.0)).clamp(0.8, 2.0)
    curl = ((1.96 - aperture) / 1.12).clamp(0.015, 0.985)
    confidence = evidence.sum(1)
    est = ((curl * evidence).sum(1) + 0.027) / (confidence + 0.075)
    est = 0.74 * est + 0.26 * est.mean(2, keepdim=True)
    return rel, w, est, confidence.clamp(max=1)


class Fingers:
    def __init__(self, rig, initial, whole, obs):
        self.xy, self.weights, self.prior, self.conf = hand_evidence(whole, obs)
        self.orient = rig.g.bone_orient[FINGERS].view(2, 5, 4, 3, 3)
        self.local = (
            self.orient.mT @ log(rig.local_rot(initial)[:, FINGERS]).view(-1, 2, 5, 4, 3, 1)
        ).squeeze(-1)
        self.hand_index = torch.as_tensor(HAND_JOINTS, device=initial.device)
        self.indices = torch.as_tensor(FINGERS, device=initial.device)
        self.gain = initial.new_tensor([1.15, 1.49, 0.92, 0.0])
        self.update = torch.zeros_like(self.prior, requires_grad=True)

    def angles(self):
        # Each finger has its own bounded curl. Retain the rest abduction and twist.
        curl = (self.prior + 0.48 * self.update.tanh()).clamp(0, 1)
        cm = curl.mean(-1)
        untouched = self.local[:, :, 1:]
        x, y, z = untouched.unbind(-1)
        y = 0.12 * y + curl[..., None] * self.gain
        fingers = torch.stack([x * 0.55, y, z * 0.7], -1)
        thumb = self.local[:, :, :1].clone()
        thumb[:, :, 0, 0, 1] += 0.32 * cm
        thumb[:, :, 0, 1, 1] += 0.45 * cm
        thumb[:, :, 0, 2, 1] += 0.55 * cm
        return torch.cat([thumb, fingers], 2), curl

    def apply(self, r):
        local, curl = self.angles()
        rot = exp((self.orient @ local[..., None]).squeeze(-1))
        now = r[:, PALM, None]
        out = []
        for v in rot.unbind(3):
            now = now @ v
            out.append(now)
        hand = torch.stack(out, 3).reshape(len(r), 40, 3, 3)
        return r.index_copy(1, self.indices, hand), curl

    def penalty(self, land, curl):
        xy = land[:, :, 6:].reshape(len(land), 2, 2, 21, 2)
        delta = xy - xy[:, :, :, :1]
        observation = (pseudo(delta - self.xy, 3) * self.weights).mean()
        prior = (curl - self.prior).square().mean()
        coherence = diff(curl).square().mean()
        return 0.38 * observation + 1.4 * prior + 3 * coherence


BALANCED = (0.65, 0.37, 1.4, 0.019)


def partial(x, amount):
    """Reduce the effect of clothing on bone placement while preserving the full shape derivative."""
    return x.detach() + amount * (x - x.detach())


class PoseFit:
    def __init__(
        self, relative=BALANCED[0], appearance=BALANCED[1], surface=BALANCED[2], identity=BALANCED[3]
    ):
        self.relative = relative
        self.appearance = appearance
        self.surface = surface
        self.identity = identity

    def begin(self, d, rig, r0, samples):
        self.hands = Fingers(rig, r0, d["whole"], d["obs"])
        self.weights = self.hands.weights
        # Strong support on distal regions, soft margin over the clothed trunk and upper thighs.
        p = rig.g.tmpl_v[samples]
        covered = (p[:, 1] > 0.61) & (p[:, 1] < 1.5) & (p[:, 0].abs() < 0.29)
        self.fabric = covered.float()
        conf = ((d["whole"][:, :, 12:18, 2] - 1.4) / 3.5).clamp(0.0, 1).square()
        self.conf = torch.cat([conf, self.weights.flatten(2)], -1)
        # Reduce unreliable 2D evidence if one wrist plausibly belongs to the other arm.
        self.body_conf = d["obs"][..., 2].clone()
        self.body_conf[:, :, 4:6] *= 0.35 + 0.65 * self.weights.mean(-1)
        self.body_conf[:, :, 2:4] *= 0.7 + 0.3 * self.weights.mean(-1)
        # Only swing changes an end point. Retain more image signal for twist around a long bone.
        bone = list(BENDS)
        end = [0, 1, 2, 3, 9, 10, 11, 33, 34, 35, 57, 58, 61, 62]
        j = rig.bind(d["refit_coefficients"])
        axis = (r0[:, bone] @ (j[:, end] - j[:, bone])[..., None]).squeeze(-1)
        self.axis = F.normalize(axis, dim=-1, eps=0.02)
        self.balance = axis.new_tensor(
            [0.85, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.65, 0.36, 0.65, 0.36]
        )[None, :, None]
        self.joint_weight = axis.new_tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.45, 1.45])[
            None
        ]
        return self.hands.update

    def alignment(self, joints, target):
        error = 100 * (joints - target)
        rel = error - error[:, 6:8].mean(1, keepdim=True)
        return (
            self.joint_weight * ((1 - self.relative) * pseudo(error, 5) + self.relative * pseudo(rel, 4))
        ).mean()

    def surface_delta(self, delta):
        return torch.cat([partial(delta[:, :61], self.appearance), delta[:, 61:]], 1)

    def screen(self, rig, bind, rest, weights, center, aa, owners, r0, scale):
        # Keep the image gradient on hand/foot rotation and fine shape, and limit its effect
        # on the proximal skeleton. The forward values still describe a single native mesh.
        motion = self.appearance
        proximal = aa[:, :-4]
        along = (proximal * self.axis).sum(-1, keepdim=True) * self.axis
        swing = proximal - along
        effective = partial(swing, motion * self.balance) + partial(along, motion + 0.55 * (1 - motion))
        attenuated = torch.cat([effective, aa[:, -4:]], 1)
        R = exp(attenuated * scale)[:, owners] @ r0
        R, curl = self.hands.apply(R)
        b = partial(bind, motion)
        q = rig.positions(b, R)
        q = q + partial(center[:, None], motion**0.5) - q[:, [60, 56]].mean(1, keepdim=True)
        skin = sampled_skin(rig.g, b, rest, q, R, weights)
        return skin, q, R, curl

    def edges(self, dist, matched, near, anchors, d):
        # Pull exposed parts closer. Treat the excess material of a shirt as slack.
        covered = self.fabric[near]
        spill = pseudo(F.relu(dist - 0.2)[..., None], 4).mean()
        gap = (matched - anchors).norm(dim=-1)
        uncovered = F.relu(gap - 0.6 - 1.1 * covered)
        coverage = (pseudo(uncovered[..., None], 4) * d["edge"][..., 2] * (1.0 - 0.38 * covered)).mean()
        return self.surface * (6.0 * spill + 0.95 * coverage)


def fit(d, rig, chain, samples, steps=80):
    policy = PoseFit()
    g = rig.g
    with torch.no_grad():
        z, r0, prior, cvrot, target, j, v, prob = prepare(d, rig, chain, samples)
    n = len(prior)
    weights = g.rig_weights[:, samples].T.contiguous()
    owners = []
    for i in range(64):
        while i not in ACTIVE:
            i = rig.parents[i]
        owners.append(ACTIVE.index(i))
    owners = torch.tensor(owners, device=j.device)
    base = prior[:, 6:8].mean(1)
    # Keep actual terminal bones independent, including all the descendants of the wrists.
    aa = torch.zeros(n, len(ACTIVE), 3, device=j.device, requires_grad=True)
    shift = torch.zeros_like(base, requires_grad=True)
    scale = aa.new_ones(1, len(ACTIVE), 1)
    scale[:, -4:] = 2.6
    # Fit one guarded identity per 12-frame track. No facial or hand identity fitting.
    dz = torch.zeros(len(z), 161, device=z.device, requires_grad=True)
    zscale = torch.cat([z.new_full((61,), 0.65), z.new_full((100,), 1.45)])
    vb = torch.cat(
        [
            g.skel_map @ g.v_id_basis[g.idx_skel][:, samples].flatten(1),
            g.v_id_basis[g.idx_body][:, samples].flatten(1),
        ]
    )

    def shaped(delta):
        db = delta @ rig.basis[:161]
        shape = j + db.view(-1, 64, 3).repeat_interleave(12, 0)
        surface_delta = policy.surface_delta(delta)
        surf = v + (surface_delta @ vb).view(-1, len(samples), 3).repeat_interleave(12, 0)
        return shape, surf

    parameters = [aa, shift, dz]
    parameters.append(policy.begin(d, rig, r0, samples))
    opt = torch.optim.Adam(parameters, lr=0.037, betas=(0.88, 0.975))
    cal = [d[k] for k in ["R", "T", "K", "D"]]
    obs = d["obs"]
    whole = d["whole"][:, :, 12:]
    # Named observations on the native feet in metres relative to the ankle.
    points = j.new_tensor([[0.000, -0.058, 0.183], [0.049, -0.058, 0.143], [0.000, -0.052, -0.032]])
    offsets = points[None, None].repeat(n, 2, 1, 1)
    offsets[:, 1, :, 0] *= -1
    sole = offsets[:, :, [0, 2]].clone()
    sole[..., 1] = -0.076
    sole[:, :, 0, 2] = 0.136
    anchors = d["edge"][..., :2]
    src = d["sdf"][:, None]
    mask_scale = src.new_tensor([src.shape[-1] - 1, src.shape[-2] - 1])
    pairs = prob.reshape(-1, 12, 2, 2)
    pair_prob = torch.minimum(pairs[:, :-1], pairs[:, 1:])
    near = None

    def evaluate(joints):
        r = exp(aa * scale)[:, owners] @ r0
        center = base + 0.18 * shift
        p = rig.positions(joints, r)
        p = p + center[:, None] - p[:, [60, 56]].mean(1, keepdim=True)
        return r, center, p

    for step in range(steps):
        opt.param_groups[0]["lr"] = 0.035 * (0.08 + 0.92 * np.cos(step / steps * np.pi / 2) ** 2)
        opt.zero_grad(set_to_none=True)
        delta = dz.tanh() * zscale
        bind, rest = shaped(delta)
        r, center, p = evaluate(bind)
        spine_rotation = r[:, :4]
        joints = p[:, GNM_JOINTS]
        # Robust 3D goal loss in cm. A calibrated projection uses original image pixels.
        alignment = policy.alignment(joints, target)
        rot = aa[:, :-4].square().mean() * 36 + aa[:, -4:].square().mean() * 8
        temporal = diff(joints * 100, 2).square().mean() * 0.65 + diff(r[:, ACTIVE]).square().mean() * 12
        identity = policy.identity
        loss = alignment + rot + temporal + identity * delta.square().sum(-1).mean()
        skin, p, r, curl = policy.screen(rig, bind, rest, weights, center, aa, owners, r0, scale)
        joints = p[:, GNM_JOINTS]
        feet = offsets @ r[:, FOOT].mT + p[:, FOOT, None]
        bottom = sole @ r[:, FOOT].mT + p[:, FOOT, None]
        uv = projection(torch.cat([joints, feet.flatten(1, 2), p[:, HAND_JOINTS], skin], 1), *cal)
        body, land, proj = uv.split([12, 48, len(samples)], dim=2)
        whconf = policy.conf
        loss = loss + policy.hands.penalty(land, curl)
        bodyloss = (pseudo(body - obs[..., :2], 6) * policy.body_conf).mean()
        err = pseudo(land - whole[..., :2], 6) * whconf
        extrem = err[:, :, :6].mean() + 0.7 * err[:, :, 6:].mean()
        plane = (prob * (bottom[..., 1] * 100).square()).mean()
        penetration = (F.relu(-bottom[..., 1] - 0.005) * 100).square().mean()
        slide = (pair_prob * diff(bottom * 100).square().sum(-1)).mean()
        contact = plane + 0.45 * penetration + 0.9 * slide
        # Penalize spill strongly and encourage coverage gently to allow loose garments.
        proj = proj.flatten(0, 1)
        distance = F.grid_sample(
            src, ((2 * proj / mask_scale) - 1)[:, None], padding_mode="border", align_corners=True
        )[:, 0, 0]

        if step % 4 == 0:
            with torch.no_grad():
                near = torch.cat(
                    [
                        torch.cdist(a, b).argmin(-1)
                        for a, b in zip(anchors.split(24), proj.split(24), strict=True)
                    ]
                )
        matched = proj.gather(1, near[..., None].expand(-1, -1, 2))
        # Discourage folding one spine segment to reach one shoulder. The chordal
        # angle has a finite gradient near identity. The free range is ~11 degrees.
        relative = spine_rotation[:, 1:4] - spine_rotation[:, :3]
        bend = relative.flatten(2).norm(dim=-1) * (0.5**0.5)
        spine = F.relu(bend - 0.19).square().mean()
        loss = loss + 150.0 * spine
        loss = (
            loss
            + policy.edges(distance, matched, near, anchors, d)
            + 0.09 * bodyloss
            + 0.14 * extrem
            + 0.17 * contact
        )
        loss.backward()
        opt.step()
    with torch.no_grad():
        proposal = z.clone()
        proposal[:, :161] += dz.tanh() * zscale
        final = rig.guard.constrain(z, proposal)
        r, center, p = evaluate(rig.bind(final).repeat_interleave(12, dim=0))
        r, curl = policy.hands.apply(r)
        local = rig.local_rot(cvrot.mT[:, None] @ r)
        rotation = (g.bone_orient.mT @ log(local)[..., None]).squeeze(-1)
        rotation[:, 5:8] = 0.0
        return {
            "coefficients": final.repeat_interleave(12, 0),
            "rotations": rotation,
            "center": center,
            "joints": p[:, GNM_JOINTS],
            "target": target,
            "pre": prior,
            "contact": prob,
            "curl": curl,
            "confidence": policy.weights,
        }
