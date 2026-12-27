"""Pixel-space keypoints and optional ONNX WholeBody observations."""

import cv2
import numpy as np


def intrinsics(size):
    """Match the focal estimate in the monocular GNM solver."""
    w, h = size
    f = np.hypot(w, h)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)


def split_whole(whole):
    """RTMW gives five facial anchors, limbs and feet, 68 face points, then both hands."""
    if whole.shape[-2:] != (133, 3) or not np.isfinite(whole).all():
        raise ValueError("Expected all 133 WholeBody points, including face and ears")
    return whole[..., np.r_[5:23, 91:133], :], whole[..., np.r_[0:5, 23:91], :]


def crop(b):
    x, y, w, h = b
    out = np.array([288, 384])
    s = max(w / out[0], h / out[1]) * 1.25
    start = np.array([x + w / 2, y + h / 2]) - s * out / 2
    return np.c_[np.eye(2) / s, -start / s], out, s, start


class WholeBody:
    """Run a 288 x 384 RTMW SimCC ONNX detector for a single selected person."""

    def __init__(self, path, threads=3):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        self.net = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name

    def __call__(self, rgb, box):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected an RGB uint8 image")
        b = np.asarray(box)
        if b.shape != (4,) or not np.isfinite(b).all() or min(b[2:]) <= 0:
            raise ValueError("Expected an xywh person box")
        A, size, scale, start = crop(b)
        patch = cv2.warpAffine(rgb, A, tuple(size))
        x = (patch.astype("f") - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
        u, v = self.net.run(None, {self.input: np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype="f")})
        if u.shape != (1, 133, 576) or v.shape != (1, 133, 768):
            raise ValueError("Expected 133 SimCC distributions at 2x resolution")
        xy = np.stack([u.argmax(-1), v.argmax(-1)], -1)[0] * (0.5 * scale) + start
        score = np.minimum(u.max(-1), v.max(-1))[0]
        return np.c_[xy, score].astype("f")


def body_points(whole):
    """Convert RTMW SimCC peaks to the [0, 1] confidences used by perspective IK."""
    points = split_whole(whole)[0][..., :12, :].astype(np.float32)
    points[..., 2] = ((points[..., 2] - 1.6) / 4).clip(0, 1)
    return points
