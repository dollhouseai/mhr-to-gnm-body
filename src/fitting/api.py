"""Fit the native body from RGB measurements without loading a neural transfer checkpoint."""

from pathlib import Path

import numpy as np
import torch

from .body import GNM_JOINTS, Rig, exp, fit, fit_unposed, log, native_mesh
from .feet import MIN_FOOT_PEAK, articulate, bounded, photo_feet
from .head import HeadTracker, fit_head, head_tensors, stack
from .observations import body_points, intrinsics, split_whole
from .stereo import Chain, start, stereo_inputs
from .surface import (
    FOOT,
    contacts,
    local_angles,
    photo_masks,
    polish,
    projection,
    projector,
    sample_surface,
)

DEFAULT_CORRESPONDENCE = Path(__file__).resolve().parents[2] / "checkpoints/mhr_gnm_correspondence.npz"


def checked(name, value, shape):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain finite values with shape {shape}")
    return value


def transfer_prior(record, frame=0):
    """Select the pose and shared body coefficients saved by src.zeroshot_infer."""
    sizes = {"z_skel": 61, "id_body": 100, "id_hand": 8}
    z = np.concatenate([checked(k, np.asarray(record[k]).reshape(-1), (n,)) for k, n in sizes.items()])
    return dict(
        coefficients=checked("coefficients", z, (169,)),
        rotations=checked("rotations", record["gnm_body_rotations"][frame], (64, 3)),
    )


class GNMFitter:
    """Use one instance per device. Photo calls have independent identities and no history."""

    def __init__(
        self,
        static_npz="assets/gnm_body_v4_static.npz",
        *,
        correspondence=DEFAULT_CORRESPONDENCE,
        device="cpu",
        head_assets=None,
    ):
        self.device = torch.device(device)
        self.rig = Rig(Path(static_npz), Path(correspondence), self.device)
        self.head_assets = Path(head_assets) if head_assets is not None else None
        self._tracker = None
        self._chain = None
        self._surface = None

    def _tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _initialize(self, points, size, box, rotations, coefficients, xyz=None):
        if (size <= 1).any() or (size != size.round()).any() or (box[:, 2:] <= 0).any():
            raise ValueError("Expected positive image dimensions and xywh boxes")
        score = points[..., 2]
        if (score < 0).any() or (score > 1).any() or ((score > 0).sum(-1) < 3).any():
            raise ValueError("Need at least three visible joints per view and scores in [0,1]")
        rig = self.rig
        z, scale = rig.guard.project(self._tensor(coefficients[None]))
        ident = z.expand(len(size), -1)
        bind = rig.bind(ident)
        inputs = (self._tensor(points), self._tensor(size), self._tensor(box))
        if rotations is None and xyz is None:
            L, P, cam, focal, _ = fit_unposed(rig, bind, *inputs)
        else:
            local = (
                exp((rig.g.bone_orient @ self._tensor(rotations)[..., None]).squeeze(-1))
                if rotations is not None
                else rig.eye.expand(len(size), 64, 3, 3)
            )
            L, P, cam, focal, _ = fit(
                rig,
                bind,
                rig.global_rot(local),
                *inputs,
                target_xyz=xyz,
                depth=0.65 if xyz is not None else 0.45,
            )
        # Without toe observations preserve plausible transferred rotations.
        L[:, FOOT] = bounded(rig.eye, L[:, FOOT])
        aa = (rig.g.bone_orient.mT @ log(L)[..., None]).squeeze(-1)
        return dict(
            coefficients=ident,
            rotations=aa,
            shape_scale=scale.expand(len(size), -1),
            camera_joints=P[:, GNM_JOINTS],
            cam_t=cam,
            focal=focal,
        )

    def _detail(self, d, record, masks, points, sizes, face, heads, *, stereo):
        if masks is None:
            # All-zero distances disable spill and edge costs with no image-sized allocation.
            d["sdf"] = self._tensor(np.zeros((len(points), 2, 2)))
            d["edge"] = self._tensor(np.zeros((len(points), 1, 3)))
        else:
            sdf, edge, clear = photo_masks(masks, sizes.astype(int), points, face.reshape(-1, 73, 3))
            d.update(sdf=self._tensor(sdf), edge=self._tensor(edge))
            if self._surface is None:
                self._surface = (sample_surface(self.rig), projector(self.rig))
            if edge[..., 2].any():
                record = polish(d, record, self.rig, *self._surface, independent=not stereo)
        if stereo:
            record = articulate(d, record, self.rig)
        elif d["sdf"].count_nonzero() or d["whole"][:, :, 12:18, 2].max() > MIN_FOOT_PEAK:
            record = photo_feet(d, record, self.rig)
        if heads is not None:
            if self.head_assets is None:
                raise ValueError("Head observations require head_assets and a prepared head_map.npz")
            d.update(head_tensors(face, heads, self._tensor))
            if masks is not None:
                d["sdf"] = d["sdf"] * self._tensor(clear)[:, None, None]
            record = fit_head(d, record, self.rig, self.head_assets, frames=12 if stereo else 1)
        return record

    @torch.no_grad()
    def _export(self, d, record, mesh):
        rig = self.rig
        params = native_mesh(rig.g, record)
        posed = params["joints_posed"][:, GNM_JOINTS]
        # The native rotations are expressed relative to the first camera.
        # Translate the resulting mesh by its measured hip midpoint in that view.
        R, T, K, D = [d[k] for k in ("R", "T", "K", "D")]
        anchor = (R[:, 0] @ record["center"][..., None]).squeeze(-1) + T[:, 0]
        cam = anchor - posed[:, 6:8].mean(1) * rig.cv
        world = (posed * rig.cv + cam[:, None] - T[:, 0, None]) @ R[:, 0]
        if not torch.allclose(world, record["joints"], atol=0.00025, rtol=0):
            raise RuntimeError("Native body replay disagrees with fitted joints")
        views = projection(world, R, T, K, D)
        if not mesh:
            params.pop("verts_posed")
        result = {
            **record,
            **params,
            "joints": world,
            "cam_t": cam,
            "keypoints": views[:, 0],
            "views_xy": views,
        }
        if not all(torch.isfinite(v).all() for v in result.values()):
            raise ValueError("Non-finite fit")
        return {k: v.detach().cpu().numpy() for k, v in result.items()}

    @torch.enable_grad()
    def fit_photo(
        self,
        points,
        size,
        box,
        *,
        rotations=None,
        coefficients=None,
        xyz=None,
        whole=None,
        mask=None,
        head=None,
        mesh=False,
    ):
        """Fit one independent photo. Inputs are unbatched, outputs retain a length-one frame axis."""
        points = checked("points", points, (12, 3))
        size = checked("size", size, (2,))
        box = checked("box", box, (4,))
        angles = None if rotations is None else checked("rotations", rotations, (64, 3))[None]
        z = np.zeros(169, "f") if coefficients is None else checked("coefficients", coefficients, (169,))
        target = None if xyz is None else checked("xyz", xyz, (12, 3))[None]
        first = self._initialize(points[None], size[None], box[None], angles, z, target)
        return self._finish_photo(first, points, size, whole, mask, head, mesh)

    def _finish_photo(self, first, points, size, whole, mask, head, mesh):
        if whole is None and head is not None:
            raise ValueError("Head observations need WholeBody face landmarks")
        whole = np.zeros((133, 3), "f") if whole is None else checked("whole", whole, (133, 3))
        body, face = split_whole(whole[None, None])
        joints = (first.pop("camera_joints") + first.pop("cam_t")[:, None]) * self.rig.cv
        first.update(joints=joints, center=joints[:, 6:8].mean(1))
        d = dict(
            R=torch.diag(self.rig.cv)[None, None],
            T=self._tensor(np.zeros((1, 1, 3))),
            K=self._tensor(intrinsics(size)[None, None]),
            D=self._tensor(np.zeros((1, 1, 5))),
            whole=self._tensor(body),
        )
        heads = stack([head], views=1) if head is not None else None
        masks = None if mask is None else [mask]
        result = self._detail(d, first, masks, points[None], size[None], face, heads, stereo=False)
        return self._export(d, result, mesh)

    def from_image(self, rgb, box, detector, *, mask=None, **kwargs):
        """Detect RTMW landmarks and optionally measure the GNM head directly on RGB."""
        whole = detector(rgb, box)
        size = rgb.shape[1::-1]
        head = self._measure_head(rgb, whole)
        return self.fit_photo(body_points(whole), size, box, whole=whole, mask=mask, head=head, **kwargs)

    def _head_tracker(self):
        if self._tracker is None:
            self._tracker = HeadTracker(self.head_assets)
        return self._tracker

    def _measure_head(self, rgb, whole):
        size = rgb.shape[1::-1]
        head = None
        if self.head_assets is not None:
            head = self._head_tracker().measure(rgb, split_whole(whole)[1], intrinsics(size))
            if head is None:
                # Missing views have zero confidence and still export a neutral expression.
                head = {key: value[0, 0] for key, value in stack([None], views=1).items()}
        return head

    @torch.enable_grad()
    def fit_stereo(
        self,
        whole,
        size,
        boxes,
        R,
        T,
        K,
        D,
        *,
        points=None,
        rotations=None,
        coefficients=None,
        masks=None,
        heads=None,
        mesh=False,
    ):
        """Fit a fixed two-camera, 12-frame clip in metres. Arrays are frame-first, then camera."""
        whole = checked("whole", whole, (12, 2, 133, 3))
        body, face = split_whole(whole)
        size = checked("size", size, (2,))
        sizes = np.tile(size, (24, 1))
        boxes = checked("boxes", boxes, (12, 2, 4))
        points = body_points(whole) if points is None else checked("points", points, (12, 2, 12, 3))
        z = np.zeros(169, "f") if coefficients is None else checked("coefficients", coefficients, (169,))
        angles = (
            None if rotations is None else checked("rotations", rotations, (12, 2, 64, 3)).reshape(24, 64, 3)
        )
        cal = {
            k: np.repeat(checked(k, v, shape)[None], 12, 0)
            for k, v, shape in [("R", R, (2, 3, 3)), ("T", T, (2, 3)), ("K", K, (2, 3, 3)), ("D", D, (2, 5))]
        }
        first = self._initialize(points.reshape(24, 12, 3), sizes, boxes.reshape(24, 4), angles, z)
        data = dict(
            **cal,
            whole=body,
            points=points,
            size=sizes.reshape(12, 2, 2),
            camera_joints=first["camera_joints"].cpu().numpy().reshape(12, 2, 12, 3),
        )
        target, ext, obs = stereo_inputs(data)
        d = {k: self._tensor(v) for k, v in dict(**cal, points=points, whole=body, ext=ext, obs=obs).items()}
        d.update(refit_coefficients=first["coefficients"][::2], refit_rotations=first["rotations"][::2])
        if self._chain is None:
            self._chain = Chain(self.rig).to(self.device)
        coeff, axes, joints, cam = start(self.rig, self._chain, d, self._tensor(target))
        record = dict(
            coefficients=coeff.expand(12, -1),
            rotations=local_angles(self.rig, cam, axes),
            joints=joints,
            center=joints[:, 6:8].mean(1),
            contact=contacts(d["ext"])[1],
            shape_scale=first["shape_scale"][::2],
        )
        if masks is not None:
            if masks.shape != (12, 2, int(size[1]), int(size[0])):
                raise ValueError("Expected masks with shape (12,2,H,W)")
            masks = masks.reshape(24, *masks.shape[-2:])
        result = self._detail(d, record, masks, points.reshape(24, 12, 3), sizes, face, heads, stereo=True)
        return self._export(d, result, mesh)
