"""Exercise the actual exported ankle guard. No body model or checkpoints required."""

import torch

from src.fitting import bounded, decompose, frame


def example():
    # Each row is a different pose. The first is a high kick with a natural relative angle.
    shin = torch.tensor([[60.0, -75.0, 15.0], [0.0, 0.0, 0.0], [25.0, -10.0, -12.0]])
    local = torch.tensor([[8.0, -12.0, 4.0], [164.0, 10.0, 35.0], [-52.0, -64.0, -50.0]])

    def rot(yxz):
        return frame(*yxz.deg2rad().unbind(-1))

    parent = rot(shin)
    foot = parent @ rot(local)
    corrected = bounded(parent, foot)
    return local, torch.stack(decompose(parent.mT @ corrected), -1).rad2deg()


if __name__ == "__main__":
    before, after = example()
    print("Relative ankle angles in degrees (yaw, pitch, roll)")
    for x, y in zip(before, after, strict=True):
        print(f"{str(x.tolist()):>24}  ->  {[round(v, 1) for v in y.tolist()]}")
