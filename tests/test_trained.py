"""Verify the released SafeTensors and exercise both inference paths."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from examples.check_weights import check, inputs
from src.fitting.body import exp
from src.fitting.feet import bounded
from src.fitting.surface import FOOT
from src.fitting.trained import DEFAULT_WEIGHTS, MotionModel, PhotoModel, TrainedFitter
from src.fitting.trained.weights import load_weights

STATIC = Path(os.environ.get("GNM_STATIC_NPZ", "assets/gnm_body_v4_static.npz"))


class WeightTests(unittest.TestCase):
    def test_all_checkpoints(self):
        check()
        entries = (DEFAULT_WEIGHTS / "SHA256SUMS").read_text().splitlines()
        paths = {line.split()[1] for line in entries}
        self.assertEqual(len(paths), 14)
        self.assertEqual(
            paths,
            {p.relative_to(DEFAULT_WEIGHTS).as_posix() for p in DEFAULT_WEIGHTS.rglob("*.safetensors")},
        )

    def test_reject_missing_or_damaged_weights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SHA256SUMS").write_text("0" * 64 + "  model.safetensors\n")
            with self.assertRaisesRegex(ValueError, "Missing checksum"):
                load_weights(root, "other.safetensors")
            (root / "model.safetensors").write_bytes(b"truncated checkpoint")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_weights(root, "model.safetensors")
        with self.assertRaisesRegex(ValueError, "evaluation fold"):
            MotionModel(exclude=0)

    def test_photo_regression(self):
        p, _, _ = inputs()
        model = PhotoModel()
        out = model(**p)
        self.assertEqual(out["coefficients"].shape, (24, 169))
        self.assertEqual(out["axes"].shape, (24, 64, 3, 3))
        torch.testing.assert_close(
            out["xyz"][0, 0], torch.tensor([0.1453961, -0.4894529, -0.1200936]), atol=2e-5, rtol=0
        )
        torch.testing.assert_close(
            out["coefficients"][0, :3], torch.tensor([-0.6603074, 0.9932906, -1.5566187]), atol=1e-4, rtol=0
        )
        torch.testing.assert_close(
            out["axes"].mT @ out["axes"], torch.eye(3).expand_as(out["axes"]), atol=1e-5, rtol=0
        )
        self.assertFalse(out["xyz"].requires_grad)
        with self.assertRaisesRegex(ValueError, "tokens"):
            model(**{**p, "tokens": p["tokens"][:, :12]})
        p["feature"][0, 1] = torch.nan
        with self.assertRaisesRegex(ValueError, "feature"):
            model(**p)


@unittest.skipUnless(STATIC.exists(), "Set GNM_STATIC_NPZ to replay the trained fitter")
class TrainedFittingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fitter = TrainedFitter(STATIC)

    def test_mesh_without_foot_observations(self):
        p, _, _ = inputs()
        out = self.fitter.fit_photo(**{k: v[0].numpy() for k, v in p.items()}, mesh=True)
        self.assertEqual(out["verts_posed"].shape, (1, 37105, 3))
        rig = self.fitter.rig
        angles = torch.from_numpy(out["rotations"])[:, FOOT]
        local = exp((rig.g.bone_orient[FOOT] @ angles[..., None]).squeeze(-1))
        torch.testing.assert_close(local, bounded(rig.eye, local), atol=1e-5, rtol=0)

    def test_stereo_shapes_and_shared_identity(self):
        p, _, cameras = inputs()

        def frames(name):
            a = p[name].numpy()
            return a.reshape(2, 12, *a.shape[1:]).swapaxes(0, 1)

        whole = np.zeros((12, 2, 133, 3), np.float32)
        whole[:, :, 5:17, :2] = frames("points")[..., :2]
        whole[:, :, 5:17, 2] = 5.5
        masks = np.zeros((12, 2, 480, 640), np.uint8)
        masks[:, :, 130:460, 140:500] = 255
        out = self.fitter.fit_stereo(
            whole,
            (640, 480),
            frames("box"),
            *cameras,
            points=frames("points"),
            feature=frames("feature"),
            tokens=frames("tokens"),
            masks=masks,
        )
        self.assertEqual(out["joints"].shape, (12, 12, 3))
        self.assertEqual(out["views_xy"].shape, (12, 2, 12, 2))
        np.testing.assert_allclose(np.diff(out["coefficients"], axis=0), 0)
        self.assertTrue(np.isfinite(out["joints"]).all())


if __name__ == "__main__":
    unittest.main()
