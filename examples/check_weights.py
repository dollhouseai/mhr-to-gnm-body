"""Check the shipped weights on synthetic observations, without external model assets."""

import torch

from examples.triangulate import measurements
from src.fitting.trained import DEFAULT_WEIGHTS, MotionModel, PhotoModel
from src.fitting.trained.calibration import Calibration


def inputs():
    _, (prior, uv, scores, R, T, K, D, size) = measurements()
    points = torch.cat((torch.Tensor(uv), torch.Tensor(scores)[..., None]), -1)
    box = torch.tensor([60.0, 50.0, 520.0, 410.0]).expand(24, -1)
    # Dummy features test the network interfaces. They carry no image information.
    photo = dict(
        points=points.flatten(0, 1),
        feature=torch.zeros(24, 1024),
        size=torch.Tensor(size).flatten(0, 1),
        box=box,
        tokens=torch.zeros(24, 13, 1280),
    )
    return photo, prior, (R, T, K, D)


def check(weights=DEFAULT_WEIGHTS):
    photo, prior, cameras = inputs()
    estimated = PhotoModel(weights)(**photo)
    motion = dict(
        joints=torch.Tensor(prior),
        xyz=estimated["xyz"].reshape(2, 12, 12, 3),
        points=photo["points"].reshape(2, 12, 12, 3),
        size=photo["size"].reshape(2, 12, 2),
        tokens=photo["tokens"].reshape(2, 12, 13, 1280),
    )
    calibration = Calibration(weights)
    if not all(torch.isfinite(v).all() for v in estimated.values()):
        raise ValueError("Non-finite photo prediction")
    for exclude in (None, *range(1, 10)):
        model = MotionModel(weights, exclude=exclude)
        for layout in ("mads15", "mads19"):
            prediction = model(**motion, layout=layout)
            world = calibration.estimate(
                prior, prediction.numpy(), motion["points"].numpy(), motion["size"].numpy(), *cameras, layout
            )
            if world.shape != (12, 12, 3) or not torch.isfinite(torch.from_numpy(world)).all():
                raise ValueError(f"Invalid motion prediction for {layout}, fold {exclude}")


if __name__ == "__main__":
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    check()
    print("Verified the photo ensembles, stereo model, calibration and nine evaluation folds.")
