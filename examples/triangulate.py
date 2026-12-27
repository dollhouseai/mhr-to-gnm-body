"""Recover a synthetic motion in metres with two cameras. No model assets required."""

import numpy as np

from src.fitting.stereo import stereo


def measurements():
    # Twelve joints in alternating left/right pairs, Y up. Two parallel cameras
    # look toward -Z from a height of 1.1 m with a 1.2 m baseline.
    rest = np.array(
        [
            [0.19, 1.4, 0],
            [-0.19, 1.4, 0],
            [0.32, 1.13, 0],
            [-0.32, 1.13, 0],
            [0.35, 0.95, 0.19],
            [-0.35, 0.95, 0.19],
            [0.10, 0.90, 0],
            [-0.10, 0.90, 0],
            [0.12, 0.49, 0.07],
            [-0.12, 0.49, 0.07],
            [0.14, 0.08, 0],
            [-0.14, 0.08, 0],
        ]
    )
    world = np.tile(rest, (12, 1, 1))
    world[:, :, 0] += np.linspace(-0.22, 0.22, 12)[:, None]
    R = np.tile(np.diag([1.0, -1.0, -1.0]), (2, 1, 1))
    T = np.array([[0.6, 1.1, 4.0], [-0.6, 1.1, 4.0]])
    K = np.tile(np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]), (2, 1, 1))
    D = np.zeros((2, 5))
    size = np.tile([640.0, 480.0], (2, 12, 1))
    camera = np.einsum("tji,cki->ctjk", world, R) + T[:, None, None]
    pix = np.einsum("ctji,cki->ctjk", camera, K)
    uv = pix[..., :2] / pix[..., 2:]
    # The prior contains no absolute position. Perturb it separately from the image noise.
    rng = np.random.default_rng(601)
    relative = camera - camera[:, :, 6:8].mean(2, keepdims=True)
    prior = relative + rng.normal(0, 0.015, relative.shape)
    uv += rng.normal(0, 0.75, uv.shape)
    return world, (prior, uv, np.ones(uv.shape[:-1]), R, T, K, D, size)


if __name__ == "__main__":
    target, args = measurements()
    fit = stereo(*args)
    print(
        f"Synthetic two-view mean joint error {1000 * np.linalg.norm(fit - target, axis=-1).mean():.1f} mm"
    )
