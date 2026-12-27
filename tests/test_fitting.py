"""Run with python -m unittest discover -s tests. GNM_STATIC_NPZ enables native mesh checks."""

import os
import unittest
from pathlib import Path

import numpy as np
import torch

from examples.ankles import example
from examples.fit_samples import refit, samples
from examples.triangulate import measurements
from src.fitting import (
    GNMFitter,
    body_points,
    bounded,
    decompose,
    frame,
    stack,
    transfer_prior,
)
from src.fitting.body import GNM_JOINTS
from src.fitting.head import average
from src.fitting.stereo import stereo
from src.fitting.surface import photo_masks

STATIC = Path(os.environ.get("GNM_STATIC_NPZ", "assets/gnm_body_v4_static.npz"))


class FittingTests(unittest.TestCase):
    def test_guards_follow_parent_for_high_kicks(self):
        before, after = example()
        torch.testing.assert_close(before[0], after[0], rtol=0, atol=0.0001)
        self.assertLess(float(after[1, 0]), 22)
        self.assertGreater(float(after[2, 1]), -38)
        self.assertLess(float(after[:, 2].abs().max()), 18)

    def test_rotation_round_trip(self):
        a = torch.rand(3, 48, 2, generator=torch.Generator().manual_seed(54)) * 2 - 1
        r = frame(*a)
        torch.testing.assert_close(torch.stack(decompose(r)), a, rtol=0, atol=1e-5)
        q = bounded(r, r @ r)
        torch.testing.assert_close(q.mT @ q, torch.eye(3).expand_as(q), atol=2e-6, rtol=0)
        torch.testing.assert_close(q, bounded(r, q), atol=2e-6, rtol=0)

    def test_ray_geometry_and_baseline(self):
        target, args = measurements()
        err = np.linalg.norm(stereo(*args) - target, axis=-1)
        self.assertLess(err.mean(), 0.018)
        prior, uv, w, R, T, K, D, size = args
        with self.assertRaisesRegex(ValueError, "centres"):
            stereo(prior, uv, w, R, T[:1].repeat(2, axis=0), K, D, size)

    def test_transfer_bridge(self):
        data = dict(
            z_skel=np.arange(61),
            id_body=np.zeros(100),
            id_hand=np.ones(8),
            gnm_body_rotations=np.arange(384).reshape(2, 64, 3),
        )
        prior = transfer_prior(data, frame=1)
        self.assertEqual(prior["coefficients"].shape, (169,))
        self.assertEqual(prior["rotations"][0, 0], 192)
        data["z_skel"] = np.zeros(62)
        with self.assertRaisesRegex(ValueError, "z_skel"):
            transfer_prior(data)

    def test_wrong_subject_and_face_outside_mask(self):
        mask = np.zeros((80, 80), np.uint8)
        mask[40:, 8:35] = 255
        points = np.array([[20, 45, 1], [20, 55, 1], [28, 71, 1]])
        face = np.array([[18, 10, 6], [20, 12, 6], [24, 10, 6]])
        sdf, edges, clear = photo_masks(
            [mask] * 3,
            np.array([[80, 80]] * 3),
            [points, points, points + [40, 0, 0]],
            [face, face + [0, 35, 0], face],
        )
        self.assertEqual(clear.tolist(), [False, True, False])
        self.assertTrue(edges[0].any())
        self.assertFalse(sdf[-1].any() or edges[-1].any())

    def test_missing_head_and_independent_photos(self):
        self.assertEqual(stack([None] * 3, views=1)["expr"].shape, (3, 1, 383))
        self.assertFalse(stack([None] * 24)["expr"].any())
        with self.assertRaises(ValueError):
            stack([None], views=2)
        w = torch.tensor([[1.0], [0.0], [0.6]])
        vals = torch.tensor([[[7.0]], [[3.0]], [[24.0]]])
        torch.testing.assert_close(average(vals, w, frames=1), torch.tensor([[7.0], [0.0], [24.0]]))

    def test_detector_layout(self):
        whole = np.zeros((2, 133, 3), np.float32)
        whole[:, 5, :] = [3, 4, 5.6]
        points = body_points(whole)
        self.assertEqual(points.shape, (2, 12, 3))
        np.testing.assert_allclose(points[0, 0], [3, 4, 1])
        self.assertFalse(points[:, 1:].any())
        with self.assertRaises(ValueError):
            body_points(whole[:, :60])


@unittest.skipUnless(STATIC.exists(), "Set GNM_STATIC_NPZ to run native-body integration tests")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = GNMFitter(STATIC)

    def test_packaged_fits(self):
        for row in samples():
            with self.subTest(image=row["image"]):
                fit = refit(self.model, row)
                self.assertEqual(fit["verts_posed"].shape, (1, 37105, 3))
                self.assertTrue(np.isfinite(fit["verts_posed"]).all())
                error = np.linalg.norm(fit["keypoints"][0] - np.asarray(row["points"])[:, :2], axis=-1)
                self.assertLess(error.mean(), 4.0)
                p = fit["joints_posed"][:, GNM_JOINTS] * [1, -1, -1] + fit["cam_t"][:, None]
                np.testing.assert_allclose(p / np.array([1, -1, -1]), fit["joints"], atol=1e-6)

    def test_without_learned_initializer(self):
        row = samples()[1]
        output = self.model.fit_photo(row["points"], row["size"], row["box"])
        residual = np.linalg.norm(output["keypoints"][0] - np.asarray(row["points"])[:, :2], axis=-1)
        self.assertLess(residual.mean(), 10.0)
        self.assertGreater(float(output["cam_t"][0, 2]), 0)

    def test_stereo_native_replay(self):
        _, (_, uv, _, R, T, K, D, _) = measurements()
        whole = np.zeros((12, 2, 133, 3), np.float32)
        whole[:, :, 5:17, :2] = uv.transpose(1, 0, 2, 3)
        whole[:, :, 5:17, 2] = 5.5
        # Draw approximate toe and heel observations around each ankle.
        for side in range(2):
            p = whole[:, :, 15 + side, :2]
            out = whole[:, :, 17 + 3 * side : 20 + 3 * side]
            out[..., :2] = p[:, :, None, :] + [[2, 18], [-2, 18], [0, 13]]
            out[..., 2] = 4.0
        boxes = np.tile([60, 50, 520, 410], (12, 2, 1))
        fit = self.model.fit_stereo(whole, (640, 480), boxes, R, T, K, D)
        self.assertEqual(fit["joints"].shape, (12, 12, 3))
        self.assertEqual(fit["views_xy"].shape, (12, 2, 12, 2))
        np.testing.assert_allclose(np.diff(fit["coefficients"], axis=0), 0)
        self.assertLess(np.linalg.norm(fit["views_xy"] - whole[:, :, 5:17, :2], axis=-1).mean(), 12.0)

    def test_missing_landmark_does_not_pull_pose(self):
        row = samples()[0]
        points = np.array(row["points"])
        points[-1] = 0
        a = self.model.fit_photo(points, row["size"], row["box"])
        points[-1] = [400, 350, 0]
        b = self.model.fit_photo(points, row["size"], row["box"])
        np.testing.assert_allclose(a["keypoints"], b["keypoints"], atol=1e-4)
        with self.assertRaisesRegex(ValueError, "visible"):
            self.model.fit_photo(0 * points, row["size"], row["box"])


if __name__ == "__main__":
    unittest.main()
