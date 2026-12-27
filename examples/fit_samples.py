"""Replay three pose estimates on the neutral GNM body, without source photos or detector weights."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.fitting import GNMFitter
from src.fitting.body import BENDS


def samples():
    return json.loads(Path(__file__).with_name("observations.json").read_text())


def refit(fitter, row):
    rotations = np.zeros((64, 3), np.float32)
    rotations[BENDS] = row["bend_rotations"]
    whole = np.zeros((133, 3), np.float32)
    whole[17:23] = row["feet"]
    return fitter.fit_photo(
        row["points"], row["size"], row["box"], rotations=rotations, xyz=row["xyz"], whole=whole, mesh=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-npz", default="assets/gnm_body_v4_static.npz")
    parser.add_argument("--output", type=Path, default=Path("outputs/samples"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fitter = GNMFitter(args.static_npz, device=args.device)
    for row in samples():
        fit = refit(fitter, row)
        name = str(row["image"])
        np.savez_compressed(args.output / f"{name}.npz", **fit, triangles=fitter.rig.g.triangles)
        err = np.linalg.norm(fit["keypoints"][0] - np.array(row["points"])[:, :2], axis=1)
        print(f"{name}   mean distance to input detections {err.mean():.2f} px")


if __name__ == "__main__":
    main()
