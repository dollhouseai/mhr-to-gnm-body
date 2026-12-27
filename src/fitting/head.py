"""Optional native GNM head tracking, identity transfer and expression refinement."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .body import exp, log
from .surface import (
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


def mapping(head, body, metadata):
    def group(d, name):
        return np.flatnonzero(d["vertex_groups"][list(d["vertex_group_names"]).index(name)] > 0.5)

    def nose(d):
        return d["template_vertex_positions"][group(d, "nose_region")].mean(0)

    src = head["template_vertex_positions"] + nose(body) - nose(head)
    dst = body["template_vertex_positions"]
    candidates = group(body, "head")
    dis, i = cKDTree(dst[candidates]).query(src)
    linked = candidates[i]
    landmarks = metadata["signatures"][0]["tasks"][0]["landmarks"]
    ix = np.asarray(landmarks["landmark_indices"])
    valid = dis[ix] < 0.001
    anchor = np.array(
        [
            [0.0, 1.57, 0.16],
            [0.031, 1.604, 0.125],
            [-0.031, 1.604, 0.125],
            [0.081, 1.58, 0.037],
            [-0.081, 1.58, 0.037],
        ]
    )
    skin = group(body, "skin_exterior")
    rough = skin[cKDTree(dst[skin]).query(anchor)[1]]
    ids = np.flatnonzero(dis < 0.00001)

    def gather(arr, idx):
        return arr[:, idx].reshape(len(arr), -1)

    a = gather(body["vertex_identity_basis"][body["idx_face"]], linked[ids]).astype("d")
    b = gather(head["vertex_identity_basis"][:170], ids).astype("d")
    # The standalone head has 170 modes, including global size. The body already sets skull size.
    transfer = np.linalg.solve(a @ a.T + 0.00018 * np.eye(len(a)), a @ b.T)
    x = gather(head["expression_basis"], ids)
    y = gather(body["expression_basis"], linked[ids])
    similarity = np.sum(x * y, axis=1) / np.maximum(
        np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1), 1.0e-12
    )
    if len(similarity) != 383 or similarity.min() < 0.999 or valid.sum() < 500:
        raise ValueError("Head and body basis mismatch")
    return dict(
        indices=linked[ix[valid]],
        dense=np.flatnonzero(valid),
        rough=rough,
        identity=transfer.astype("f"),
        similarity=similarity,
    )


class HeadTracker:
    def __init__(self, assets, threads=3):
        from gnm.prediction.predictors import gmr, landmarks
        from gnm.prediction.predictors.backends.tflite import TFLiteOptions
        from gnm.prediction.predictors.core.camera import PinholeIntrinsics
        from gnm.prediction.predictors.core.rectangle import Rectangle

        self.box = Rectangle
        self.camera = PinholeIntrinsics
        kw = {"backend_options": TFLiteOptions(num_threads=threads)}
        self.dense = landmarks.LandmarkModel.from_custom_dir(assets / "edge_xxs", **kw)
        self.net = gmr.GMRModel.from_custom_dir(
            assets / "vit_large", signature="inference_with_camera_to_image", **kw
        )

    def measure(self, rgb, face, K):
        # The 68 WholeBody face points are used for localization only.
        points = face[5:, :2]
        size = np.ptp(points, axis=0)
        full = max(size)
        if full < 6 or not np.isfinite(face).all():
            return None
        mid = (points.max(0) + points.min(0)) / 2
        # In profile, the visible RTMW landmarks can collapse to the near cheek.
        extent = max(full, 1.16 * np.max(np.linalg.norm(face[3:5, :2] - face[0, :2], axis=1)))
        side = np.clip(extent, full, full * 1.65)
        if size[0] < 0.65 * size[1]:
            ear = face[3 + int(face[4, 2] > face[3, 2]), :2]
            mid = 0.76 * mid + 0.24 * ear
        roi = self.dense.roi_from_box(self.box(top_left=mid - side / 2, size=[side, side]))
        pred = self.dense.predict_from_rois([rgb], [roi], refinement_steps=1)
        uv = pred.image_coordinates[0]
        std = pred.normalized_sigmas[0].reshape(len(uv), -1).mean(-1)
        span = np.ptp(uv, axis=0)
        if (
            not np.isfinite(uv).all()
            or not np.isfinite(std).all()
            or np.min(span) < 6
            or max(span) > side * 3.55
        ):
            return None
        if np.linalg.norm(np.median(uv, axis=0) - mid) > side * 0.73 or np.median(std) > 0.085:
            return None
        roi = self.net.roi_from_points(uv, image_size=rgb.shape[1::-1])
        intrinsics = self.camera(camera_to_image=np.asarray(K[None], dtype=np.float32))
        out = self.net.predict_from_rois([rgb], [roi], camera_to_image=intrinsics.crop([roi]))
        ans = dict(
            uv=uv,
            sigma=std,
            rot=out.rotations[0],
            expr=out.expression[0],
            identity=out.identity[0],
            translation=out.translation[0],
        )
        if not all(np.isfinite(q).all() for q in ans.values()):
            return None
        return ans

    def track(self, images, face, K):
        """Images and face landmarks are camera-first. K is in full-resolution pixels."""
        if len(images) != 2 or any(len(cam) != 12 for cam in images) or face.shape != (2, 12, 73, 3):
            raise ValueError("Expected two synchronized 12-frame sequences")
        return stack([self.measure(images[c][i], face[c, i], K[c]) for i in range(12) for c in range(2)])


HEAD_SHAPES = {
    "uv": (729, 2),
    "sigma": (729,),
    "rot": (4, 3),
    "expr": (383,),
    "identity": (253,),
    "translation": (3,),
}


def stack(obs, *, views=2):
    """Keep missing views as zero-confidence slots in a frame-major observation batch."""
    if views not in (1, 2) or not obs or len(obs) % views:
        raise ValueError("Incomplete head observations")
    out = {k: np.zeros((len(obs), *shape), np.float32) for k, shape in HEAD_SHAPES.items()}
    out["sigma"].fill(1.0)
    for i, record in enumerate(obs):
        if record is not None:
            for k, shape in HEAD_SHAPES.items():
                if k not in record or np.shape(record[k]) != shape or not np.isfinite(record[k]).all():
                    raise ValueError(f"Invalid head observation for {k}")
                out[k][i] = record[k]
    return {k: v.reshape(-1, views, *v.shape[1:]) for k, v in out.items()}


def head_tensors(face, observations, tensor):
    block = {"face": tensor(face)}
    for key, dims in HEAD_SHAPES.items():
        if key == "translation":
            continue
        v = observations.get(key)
        if v is None or v.shape != (*face.shape[:2], *dims) or not np.isfinite(v).all():
            raise ValueError(f"Missing or invalid GNM head observations for {key}")
        block[key] = tensor(v)
    return block


def average(x, weight, span=1.0, *, frames=12):
    """Symmetric normalized temporal interpolation. Empty tracks get a neutral value."""
    v = torch.arange(frames, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * ((v - v[:, None]) / span) ** 2)
    views = weight.shape[1]
    w = weight.reshape(-1, frames, views)
    p = x.reshape(len(w), frames, views, -1)
    total = kernel @ w.sum(-1, keepdim=True)
    return ((kernel @ (p * w[..., None]).sum(2)) / total.clamp_min(1e-6)).reshape(len(x), -1)


def support(d):
    # Do not allow a back of head, mismatched ROI or blurry profile to drive a smile.
    R = exp(d["rot"])
    absolute = d["R"].mT @ R[:, :, 0] @ R[:, :, 1]
    face = d["face"]
    ray = torch.cat(
        [
            (face[:, :, 0, :2] - d["K"][:, :, :2, 2]) / d["K"][:, :, [0, 1], [0, 1]],
            torch.ones_like(face[:, :, 0, 2:]),
        ],
        -1,
    )
    facing = -(F.normalize(ray, dim=-1) * (R[:, :, 0] @ R[:, :, 1])[..., 2]).sum(-1)
    sigma = d["sigma"].median(-1).values
    reliable = ((0.078 - sigma) / 0.064).clamp(0, 1) * ((facing + 0.12) / 0.78).clamp(0, 1)
    confidence = ((face[:, :, 5:, 2].mean(-1) - 3.65) / 1.8).clamp(0, 1)
    size = (d["uv"].amax(-2) - d["uv"].amin(-2)).amin(-1)
    reliable = reliable * confidence * ((size - 7) / 11).clamp(0, 1)
    return absolute, reliable


def neck_basis(rig):
    P, mat = fixed_joints(rig, [0, 1, 2, 3, *range(8, 64)])
    return F.normalize(P @ mat[:, 5, 1], dim=0).to(rig.basis)


def fit_head(d, out, rig, assets, *, steps=92, frames=12):
    """Fit independent identities, with 12-frame temporal terms only on real tracks."""
    if frames not in (1, 12) or len(out["joints"]) % frames:
        raise ValueError("Expected independent photos or complete 12-frame tracks")
    count = frames * d["face"].shape[1]
    g = rig.g
    n = len(out["joints"])
    z = out["coefficients"]
    with np.load(assets / "head_map.npz") as f:
        ix = torch.as_tensor(f["dense"], device=z.device)
        ids = torch.as_tensor(np.r_[f["indices"], f["rough"]], device=z.device)
        mapper = torch.as_tensor(f["identity"], device=z.device)
    head_skin = torch.as_tensor(np.flatnonzero(g.vg["skin_exterior"] & g.vg["head"])[::31], device=z.device)
    ids = torch.cat([ids, head_skin])
    cam, base = world_axes(d, out, rig)
    spine = base[:, 3]
    absolute, score = support(d)
    rel = log(spine[:, None].mT @ absolute)
    score = score * ((2.62 - rel.norm(dim=-1)) / 0.55).clamp(0, 1)
    # The four head rotations use the standalone camera frame. Compose neck and skull
    # before converting to the parent-relative bone frame of this particular body.
    init = average(rel, score, 1.8, frames=frames)
    init = init * (1.80 / init.norm(dim=-1, keepdim=True).clamp_min(1.8))
    visible = score.amax(1) > 0.095
    reliability = (score.amax(1) / 0.55).clamp(0, 1) * visible
    eyes = (
        average(d["rot"][:, :, 2:].flatten(2), score, 1.0, frames=frames).view(n, 2, 3).clamp(-0.48, 0.48)
        * reliability[:, None, None]
    )
    prior = average(d["expr"], score, 0.74, frames=frames) * reliability[:, None]
    conf = score.reshape(-1, count, 1)
    obs = d["identity"][:, :, :170].reshape(-1, count, 170)
    coef = (obs * conf).sum(1) / conf.sum(1).clamp_min(1.0)
    face_id = (0.55 * (coef @ mapper.mT)).clamp(-1.8, 1.8).repeat_interleave(frames, 0)
    ident = g.build_identity_batch(*z.split([61, 100, 8], -1), id_face=face_id)
    vb, j0 = g.bind_pose(ident)
    scale_axis = neck_basis(rig)
    length = z.new_zeros((n // frames, 1), requires_grad=True)
    basis = (scale_axis @ g.skel_map) @ g.v_id_basis[g.idx_skel][:, ids].flatten(1)
    shift = (scale_axis @ rig.basis[:61]).reshape(64, 3)
    vb = vb[:, ids].contiguous()
    weights = g.rig_weights[:, ids].mT.contiguous()
    expr = g.expr_basis[:, ids].flatten(1).contiguous()
    uv = d["uv"][:, :, ix]
    sigma = d["sigma"][:, :, ix]
    evidence = score[..., None] * (0.011 / sigma.clamp_min(0.006)).clamp(0.08, 1.8)
    sparse = d["face"][:, :, :5]
    w = ((sparse[..., 2] - 3.7) / 2.8).clamp(0, 1).square()
    w[:, :, :3] *= ((d["face"][:, :, 5:, 2].mean(-1) - 3.7) / 1.7).clamp(0.0, 1.0)[..., None]
    cal = [d[k] for k in ["R", "T", "K", "D"]]
    bones = torch.tensor([4, 5, 6, 7], device=z.device)
    turn = torch.zeros_like(init, requires_grad=True)
    neck = torch.zeros_like(init, requires_grad=True)
    detail = torch.zeros_like(prior, requires_grad=True)
    opt = torch.optim.Adam([turn, neck, detail, length], lr=0.052)
    limits = z.new_tensor([1.23, 1.96, 1.12])

    def evaluate(h):
        bind = j0 + h[..., None] * shift
        pose = limits * torch.tanh((init + turn) / limits)
        support = 0.33 * pose + 0.73 * neck.tanh()
        if frames == 1:
            # Monocular crops cannot resolve large out-of-plane neck bends.
            support = support * (0.78 / support.norm(dim=-1, keepdim=True).clamp_min(0.78))
        axis = spine @ exp(pose)
        r = base.index_copy(
            1,
            bones,
            torch.cat([(spine @ exp(support))[:, None], axis[:, None], axis[:, None] @ exp(eyes)], 1),
        )
        p = positions(rig, bind, r, out["center"])
        coeff = prior + reliability[:, None] * 0.28 * detail.tanh()
        return pose, support, r, p, coeff, bind

    for i in range(steps):
        opt.param_groups[0]["lr"] = 0.062 * (0.06 + 0.94 * np.cos(i / steps * np.pi / 2) ** 2)
        opt.zero_grad(set_to_none=True)
        h = (3.0 * length.tanh()).repeat_interleave(frames, 0)
        pose, support_pose, r, p, coeff, bind = evaluate(h)
        skin = sampled_skin(g, bind, vb + (coeff @ expr + h * basis).reshape_as(vb), p, r, weights)
        dense, rough, cloud = projection(skin, *cal).split([len(ix), 5, len(head_skin)], 2)
        spill = outside_mask(d["sdf"], cloud.flatten(0, 1), 0.45)
        mass = (pseudo(dense - uv, 3.5) * evidence).mean()
        lmk = (pseudo(rough - sparse[..., :2], 4.5) * w).mean()
        orient = ((r[:, None, 5] - absolute).square().sum((-1, -2)) * score).mean()
        reg = (
            pose.square().mean()
            + 1.2 * support_pose.square().mean()
            + 0.45 * (pose - support_pose).square().mean()
        )
        smooth = 0.0
        if frames > 1:
            smooth = diff(r[:, [4, 5]]).square().mean() + 0.8 * diff(r[:, [4, 5]], 2).square().mean()
        loss = (
            3.8 * mass
            + 0.85 * lmk
            + 7.0 * orient
            + 1.4 * reg
            + 75 * smooth
            + 5 * (coeff - prior).square().mean()
        )
        loss = loss + 3.2 * spill + 0.05 * h.square().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        h = (3.0 * length.tanh()).repeat_interleave(frames, 0)
        z1 = z.clone()
        z1[:, :61] += h * scale_axis
        guarded = rig.guard.constrain(z[::frames], z1[::frames]).repeat_interleave(frames, 0)
        h = ((guarded[:, :61] - z[:, :61]) * scale_axis).sum(-1, keepdim=True)
        _, _, r, p, coeff, _ = evaluate(h)
        aa = out["rotations"].clone()
        aa[:, bones] = local_angles(rig, cam, r)[:, bones]
        return {
            **out,
            "coefficients": guarded,
            "rotations": aa,
            "expression": coeff,
            "face_id": face_id,
            "head_score": score,
            "valid": visible,
        }


def build_head_map(assets, static_npz):
    """Build the correspondence locally from compatible V4 head and body assets."""
    import json
    from pathlib import Path

    assets = Path(assets)
    metadata = json.loads((assets / "edge_xxs/metadata.json").read_text())
    with np.load(assets / "gnm_head.npz") as h, np.load(static_npz) as b:
        result = mapping(h, b, metadata)
    np.savez(assets / "head_map.npz", **result)
