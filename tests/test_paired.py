"""Check depth-order cues, two-view calibration and kinematic safeguards."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from examples.check_weights import inputs
from src.fitting.trained import DEFAULT_WEIGHTS, TrainedFitter
from src.fitting.trained.limbs import adjust, observations
from src.fitting.trained.paired import PairedCalibration, support_targets

STATIC = Path(os.environ.get("GNM_STATIC_NPZ", "assets/gnm_body_v4_static.npz"))


class PairedTests(unittest.TestCase):
    def test_missing_landmarks_preserve_measurements(self):
        points = inputs()[0]["points"][0].numpy()
        out, swap = observations(points, np.zeros((133, 3)), 500)
        self.assertFalse(swap)
        np.testing.assert_array_equal(out, points)

    def test_bilateral_conflict_requires_two_reliable_knees(self):
        p = np.zeros((12, 3), "f")
        p[8:10] = [[110, 130, 0.9], [190, 230, 0.33]]
        whole = np.zeros((133, 3), "f")
        whole[13:15] = [[192, 233, 5.2], [111, 128, 5.1]]
        old = p.copy()
        obs, swap = observations(p, whole, 490)
        self.assertTrue(swap)
        self.assertGreater(obs[8, 0], obs[9, 0])
        np.testing.assert_array_equal(old, p)
        whole[13, 2] = 0.4
        self.assertFalse(observations(p, whole, 490)[1])

    def test_pose_mode_preserves_depth_for_small_image_errors(self):
        rig = SimpleNamespace(eye=torch.eye(3))
        xyz = torch.zeros(1, 12, 3)
        xyz[0, 10, 0] = 0.2
        first = dict(camera_joints=xyz, cam_t=torch.tensor([[0.0, 0.0, 3.0]]), focal=torch.tensor([[600.0]]))
        xy = np.tile([320.0, 240.0, 0.92], (12, 1))
        xy[10, 0] += 56
        whole = np.zeros((133, 3))
        whole[5:17] = xy
        whole[5:17, 2] = 5
        adjust(rig, first, xy, whole, [640, 480], [0, 0, 480, 430])
        self.assertIs(first["camera_joints"], xyz)

    def test_support_is_local_to_the_current_track(self):
        x = np.zeros((24, 12, 3))
        x[12:, 10:, 1] = 0.25
        y = support_targets(x)
        np.testing.assert_array_equal(y[12:], x[12:])
        np.testing.assert_array_equal(y[:, :6], x[:, :6])
        self.assertTrue((y[:12, 6:8, 1] > 0).all())
        self.assertTrue((y[:12, 10:, 1] < 0.071).all())

    def test_excluded_weights(self):
        full = PairedCalibration(DEFAULT_WEIGHTS)
        for participant in range(100, 105):
            fold = PairedCalibration(DEFAULT_WEIGHTS, participant)
            self.assertFalse(np.array_equal(full.weight, fold.weight))
        with self.assertRaisesRegex(ValueError, "excluded"):
            PairedCalibration(DEFAULT_WEIGHTS, 3)

    @unittest.skipUnless(STATIC.exists(), "Requires a local GNM rig")
    def test_native_pair_without_motion_network(self):
        photo, _, cameras = inputs()

        def sequence(k):
            return photo[k].numpy().reshape(2, 12, -1).swapaxes(0, 1)

        points = sequence("points").reshape(12, 2, 12, 3)
        whole = np.zeros((12, 2, 133, 3), "f")
        whole[:, :, 5:17] = points
        whole[:, :, 5:17, 2] = 5.0
        masks = np.zeros((12, 2, 480, 640), np.uint8)
        masks[:, :, 130:460, 140:500] = 255
        model = TrainedFitter(STATIC, paired=True, exclude=100)
        with patch("src.fitting.trained.fitter.MotionModel", side_effect=AssertionError):
            result = model.fit_stereo(
                whole,
                (640, 480),
                sequence("box"),
                *cameras,
                masks=masks,
                layout="mads15",
                points=points,
                feature=sequence("feature"),
                tokens=sequence("tokens").reshape(12, 2, 13, 1280),
                mesh=True,
            )
        self.assertTrue(np.isfinite(result["verts_posed"]).all())
        self.assertEqual(result["joints"].shape, (12, 12, 3))
        np.testing.assert_array_equal(np.diff(result["coefficients"], axis=0), 0.0)
        self.assertLess(np.linalg.norm(result["rotations"][:, [62, 58]], axis=-1).max(), np.pi / 2)
