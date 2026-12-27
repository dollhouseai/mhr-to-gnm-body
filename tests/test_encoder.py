"""Check encoder selection, crop geometry and stereo ordering without external vision assets."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.fitting.trained import ImageEncoder, TrainedFitter
from src.fitting.trained.vision import PoseCrops, pose_grid


class EncoderTests(unittest.TestCase):
    def test_pose_grid(self):
        boxes = torch.tensor([[10.0, 20.0, 60.0, 80.0], [10.0, 20.0, 120.0, 40.0]])
        points = torch.tensor(
            [[[40.0, 60.0, 0.65], [77.5, 110.0, 0.2]], [[70.0, 40.0, 0.9], [-5.0, -60.0, 1.0]]]
        )
        expected = torch.tensor([[[0.0, 0.0, 0.65], [1.0, 1.0, 0.2]], [[0.0, 0.0, 0.9], [-1.0, -1.0, 1.0]]])
        torch.testing.assert_close(pose_grid(points, boxes), expected)

    def test_native_rgb_without_backbone(self):
        # Stand in only for ViTPose. The spatial sampling and learned encoder run with the shipped weights.
        def detect(pose, images, boxes):
            n = len(images)
            points = torch.tensor([30.0, 40.0, 0.8]).expand(n, 17, 3)
            pose.embedding = torch.zeros(n, 1024)
            for k in (12, 18, 24):
                pose._capture(k, None, None, torch.zeros(n, 192, 1024))
            return points, torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255

        black = np.zeros((256, 192, 3), np.uint8)
        white = np.full_like(black, 255)
        box = [0, 0, 60, 80]
        with (
            patch.object(PoseCrops, "__init__", return_value=None),
            patch.object(PoseCrops, "detect", detect),
            patch("src.fitting.trained.encode.BodyTokens", side_effect=AssertionError),
            patch("torch.hub.load", side_effect=AssertionError),
            patch("torch.load", side_effect=AssertionError),
        ):
            encoder = ImageEncoder("local")
            encoder.pose.stages = {}
            batch = encoder.batch([black, white], [box, box])
            sample = encoder(black, box)
            self.assertEqual(batch["tokens"].shape, (2, 13, 1280))
            self.assertTrue(np.isfinite(batch["tokens"]).all())
            self.assertFalse(np.array_equal(batch["tokens"][0], batch["tokens"][1]))
            self.assertEqual(encoder.pose.stages, {})
            np.testing.assert_array_equal(sample["size"], [192, 256])
            np.testing.assert_allclose(batch["tokens"][0], sample["tokens"], atol=0.002, rtol=0.002)
            with self.assertRaisesRegex(ValueError, "xywh"):
                encoder(black, [1, 1, 0, 50])
            with self.assertRaisesRegex(ValueError, "uint8"):
                encoder(black.astype(float), box)

    def test_explicit_reference_path(self):
        with self.assertRaisesRegex(ValueError, "requires a backbone"):
            ImageEncoder("pose", dinov3_source="hub")
        with (
            patch("src.fitting.trained.encode.Encoder"),
            patch("src.fitting.trained.encode.BodyTokens") as ref,
        ):
            ImageEncoder("pose", "reference", dinov3_source="hub")
            ref.assert_called_once_with("reference", "cpu", hub="hub", cpu_float32=True)

    def test_stereo_keeps_cameras_and_frames_together(self):
        sequence = np.arange(24, dtype=np.uint8).reshape(12, 2)
        rgb = np.broadcast_to(sequence[:, :, None, None, None], (12, 2, 8, 16, 3))
        boxes = np.tile([0, 0, 16, 8], (12, 2, 1))
        tracker = Mock()
        fitter = SimpleNamespace(
            native=SimpleNamespace(head_assets="local", _head_tracker=lambda: tracker), fit_stereo=Mock()
        )

        def observe(images, boxes):
            ids = images[:, 0, 0, 0]

            def values(n, d):
                return np.broadcast_to(ids[:, None, None], (len(ids), n, d))

            return {"points": values(12, 3), "feature": values(1, 1024)[:, 0], "tokens": values(13, 1280)}

        def detector(image, box):
            return np.full((133, 3), image[0, 0, 0], np.float32)

        TrainedFitter.from_stereo(
            fitter,
            rgb,
            boxes,
            None,
            None,
            None,
            None,
            masks=rgb[..., 0],
            encoder=SimpleNamespace(batch=observe),
            detector=detector,
            batch_size=5,
        )
        call = fitter.fit_stereo.call_args
        self.assertEqual(call.args[1], (16, 8))
        np.testing.assert_array_equal(call.args[0][:, :, 0, 0], sequence)
        np.testing.assert_array_equal(call.kwargs["tokens"][:, :, 0, 0], sequence)
        np.testing.assert_array_equal(tracker.track.call_args.args[1][:, :, 0, 0], sequence.T)
        self.assertIs(call.kwargs["heads"], tracker.track.return_value)


if __name__ == "__main__":
    unittest.main()
