"""Run the trained GNM photometric priors with the native body, feet and face solvers."""

from pathlib import Path

import numpy as np
import torch

from ..api import DEFAULT_CORRESPONDENCE, GNMFitter, checked
from ..body import GNM_JOINTS, fit, log
from ..feet import MIN_FOOT_PEAK, articulate, bounded
from ..head import fit_head, head_tensors
from ..observations import split_whole
from ..stereo import centered
from ..surface import FOOT, polish, projector, sample_surface, silhouette
from .calibration import Calibration
from .chain import MotionChain
from .limbs import adjust
from .motion import MotionModel
from .paired import PairedCalibration
from .photo import PhotoModel
from .refine import fit as refine_body
from .weights import DEFAULT_WEIGHTS


class TrainedFitter:
    """Load the photo ensembles once. Motion and calibration weights load on the first stereo call."""

    def __init__(
        self,
        static_npz="assets/gnm_body_v4_static.npz",
        *,
        weights=DEFAULT_WEIGHTS,
        device="cpu",
        head_assets=None,
        correspondence=DEFAULT_CORRESPONDENCE,
        exclude=None,
        paired=False,
        overlay=False,
    ):
        self.weights = Path(weights)
        self.native = GNMFitter(
            static_npz, device=device, head_assets=head_assets, correspondence=correspondence
        )
        self.rig = self.native.rig
        self.device = self.native.device
        self.photo = PhotoModel(self.weights, device=device)
        self.exclude = exclude
        self.paired = paired
        self.overlay = overlay
        self.chain = None
        self.motion = None
        self._neutral = [
            i for i, name in enumerate(self.rig.g.joint_names) if i in (5, 6, 7) or name.endswith("_4")
        ]

    @torch.no_grad()
    def _initial(self, points, feature, size, box, tokens, *, single, refit_feet=False):
        """Use the photo prior independently per frame even when fitting both camera tracks."""
        rig = self.rig
        args = [self.native._tensor(v) for v in (points, feature, size, box, tokens)]
        out = self.photo(*args)
        z = out["coefficients"]
        if single:
            z, scale = rig.guard.project(z)
        local = rig.local_rot(out["axes"])
        local[:, self._neutral] = rig.eye
        local, positions, cam, focal, _ = fit(
            rig,
            rig.bind(z),
            rig.global_rot(local),
            args[0],
            args[2],
            args[3],
            target_xyz=out["xyz"],
            depth=0.65,
        )
        # With toe and heel observations, the ankle solver applies the limit after
        # silhouette refinement. Clipping the initial pose changes that refinement.
        if single and not refit_feet:
            local[:, FOOT] = bounded(rig.eye, local[:, FOOT])
        aa = (rig.g.bone_orient.mT @ log(local)[..., None]).squeeze(-1)
        result = dict(rotations=aa, coefficients=z, camera_joints=positions[:, GNM_JOINTS])
        if single:
            result.update(cam_t=cam, focal=focal, shape_scale=scale)
        else:
            result["xyz"] = out["xyz"]
        return result

    @torch.enable_grad()
    def fit_photo(self, points, size, box, *, feature, tokens, whole=None, mask=None, head=None, mesh=False):
        """Fit a single set of unbatched image features from ImageEncoder."""
        values = [np.asarray(v) for v in (points, feature, size, box, tokens)]
        if whole is not None:
            whole = checked("whole", whole, (133, 3))
        refit_feet = whole is not None and whole[17:23, 2].max() > MIN_FOOT_PEAK
        first = self._initial(*(v[None] for v in values), single=True, refit_feet=refit_feet)
        if whole is not None and whole[5:23, 2].max() > MIN_FOOT_PEAK:
            adjust(self.rig, first, values[0], whole, values[2], values[3], overlay=self.overlay)
        return self.native._finish_photo(first, values[0], values[2], whole, mask, head, mesh)

    def from_image(self, rgb, box, detector, *, encoder, mask=None, mesh=False):
        """Measure one RGB image with the user's local encoders and optional head tracker."""
        whole = detector(rgb, box)
        head = self.native._measure_head(rgb, whole)
        return self.fit_photo(**encoder(rgb, box), whole=whole, head=head, mask=mask, mesh=mesh)

    def from_stereo(
        self, rgb, boxes, R, T, K, D, *, masks, detector, encoder, layout="mads19", mesh=False, batch_size=4
    ):
        """Fit one person from synchronized RGB, boxes and masks, in frame-first order."""
        rgb = np.asarray(rgb)
        if rgb.ndim != 5 or rgb.shape[:2] != (12, 2) or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected RGB uint8 frames (12, 2, H, W, 3)")
        if masks.shape != rgb.shape[:-1] or masks.dtype != np.uint8:
            raise ValueError("Expected a matching uint8 mask for every frame and camera")
        if batch_size < 1:
            raise ValueError("Expected a positive batch size")
        boxes = checked("boxes", boxes, (12, 2, 4))
        frames = rgb.reshape(24, *rgb.shape[2:])
        regions = boxes.reshape(24, 4)
        values = [
            encoder.batch(frames[i : i + batch_size], regions[i : i + batch_size])
            for i in range(0, 24, batch_size)
        ]
        tracks = {}
        for key in ("points", "feature", "tokens"):
            v = np.concatenate([x[key] for x in values])
            tracks[key] = v.reshape(12, 2, *v.shape[1:])
        whole = np.stack([detector(im, box) for im, box in zip(frames, regions, strict=True)]).reshape(
            12, 2, 133, 3
        )
        heads = None
        if self.native.head_assets is not None:
            _, face = split_whole(whole)
            heads = self.native._head_tracker().track(rgb.swapaxes(0, 1), face.swapaxes(0, 1), K)
        return self.fit_stereo(
            whole,
            rgb.shape[2:4][::-1],
            boxes,
            R,
            T,
            K,
            D,
            masks=masks,
            heads=heads,
            layout=layout,
            mesh=mesh,
            **tracks,
        )

    def _load_stereo(self):
        if self.chain is None:
            if self.paired:
                self.calibration = PairedCalibration(self.weights, self.exclude)
            else:
                self.calibration = Calibration(self.weights)
                self.motion = MotionModel(self.weights, device=self.device, exclude=self.exclude)
            self.chain = MotionChain(self.rig).to(self.device)
            self.samples = sample_surface(self.rig)
            self.projector = projector(self.rig)

    @torch.no_grad()
    def _stereo_prior(self, points, feature, size, boxes, tokens, layout, whole, R, T, K, D):
        """Estimate camera-space tracks, then fuse the two views in metric world coordinates."""
        sizes = np.tile(size.astype(np.int64), (12, 1))
        views = [
            self._initial(points[:, c], feature[:, c], sizes, boxes[:, c], tokens[:, c], single=False)
            for c in range(2)
        ]
        raw = np.stack([centered(v["camera_joints"].cpu().numpy()) for v in views])
        tensor = self.native._tensor
        camera_sizes = np.stack([sizes, sizes])
        data = dict(
            points=points, size=camera_sizes.swapaxes(0, 1), camera_joints=raw.swapaxes(0, 1), whole=whole
        )
        for key, value in zip(("R", "T", "K", "D"), (R, T, K, D), strict=True):
            data[key] = np.repeat(value[None], 12, 0)
        if self.paired:
            data["xyz"] = np.stack([v["xyz"].cpu().numpy() for v in views], axis=1)
            self.calibration.targets(data, layout)
            goal = data["targets"]
        else:
            correction = self.motion(
                tensor(raw),
                torch.stack([v["xyz"] for v in views]),
                tensor(points.swapaxes(0, 1)),
                tensor(camera_sizes),
                tensor(tokens.swapaxes(0, 1)),
                layout,
            )
            goal = self.calibration.estimate(
                raw, correction.cpu().numpy(), points.swapaxes(0, 1), camera_sizes, R, T, K, D, layout
            )
            data["goal"] = goal
            self.calibration.targets(data, layout)
        z = torch.stack([v["coefficients"] for v in views]).mean(0)
        # Centre and rotate in double precision before the float32 IK iterations.
        camera_goal = centered(goal) @ R[0].T
        shared, rotation = self.chain.initialize(
            self.rig, views[0], z, tensor(goal), tensor(R[0]), tensor(camera_goal)
        )
        data.update(refit_coefficients=shared, refit_rotations=rotation)
        return data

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
        points,
        feature,
        tokens,
        masks,
        layout="mads19",
        heads=None,
        mesh=False,
    ):
        """Fit a 12-frame stereo pair. All observation arrays use (frame, camera, ...) order."""
        size = checked("size", size, (2,))
        if min(size) < 2 or (size != size.round()).any():
            raise ValueError("Invalid image size")
        if masks.dtype != np.uint8 or masks.shape != (12, 2, int(size[1]), int(size[0])):
            raise ValueError("Expected uint8 masks (12, 2, H, W)")
        if layout not in ("mads15", "mads19"):
            raise ValueError("Expected mads15 or mads19")
        if heads is not None and self.native.head_assets is None:
            raise ValueError("Supplying head observations requires head_assets")
        # Keep calibration in double precision during ray alignment.
        cal = {}
        for name, v, shape in [("R", R, (2, 3, 3)), ("T", T, (2, 3)), ("K", K, (2, 3, 3)), ("D", D, (2, 5))]:
            val = np.asarray(v, dtype=np.float64)
            if val.shape != shape or not np.isfinite(val).all():
                raise ValueError(f"Expected finite {name} with shape {shape}")
            cal[name] = val
        whole = checked("whole", whole, (12, 2, 133, 3))
        points = checked("points", points, (12, 2, 12, 3))
        boxes = checked("boxes", boxes, (12, 2, 4))
        feature = checked("feature", feature, (12, 2, 1024))
        tokens = checked("tokens", tokens, (12, 2, 13, 1280))
        body, face = split_whole(whole)
        self._load_stereo()
        data = self._stereo_prior(points, feature, size, boxes, tokens, layout, body, **cal)
        pairs = [
            silhouette(masks[i, c], data["obs"][i, c, :2, 1].mean()) for i in range(12) for c in range(2)
        ]
        data["sdf"], data["edge"] = (np.stack(v) for v in zip(*pairs, strict=True))
        d = {k: self.native._tensor(v) for k, v in data.items()}
        result = refine_body(d, self.rig, self.chain, self.samples)
        result = polish(d, result, self.rig, self.samples, self.projector)
        result = articulate(d, result, self.rig, paired=self.paired)
        if heads is not None:
            d.update(head_tensors(face, heads, self.native._tensor))
            result = fit_head(d, result, self.rig, self.native.head_assets)
        return self.native._export(d, result, mesh)
