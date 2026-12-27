"""Fit twelve frames in two calibrated views. See examples/README.md for array shapes."""

import argparse
from pathlib import Path

import numpy as np

from src.fitting import GNMFitter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--static-npz", default="assets/gnm_body_v4_static.npz")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/stereo.npz"))
    args = parser.parse_args()
    model = GNMFitter(args.static_npz, device=args.device)
    with np.load(args.clip) as f:
        inputs = {k: f[k] for k in ("whole", "size", "boxes", "R", "T", "K", "D")}
        inputs.update({k: f[k] for k in ("masks", "points", "rotations", "coefficients") if k in f})
    result = model.fit_stereo(**inputs, mesh=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cameras = {k: inputs[k] for k in ("R", "T", "K", "D")}
    np.savez_compressed(args.output, **result, **cameras, triangles=model.rig.g.triangles)
    print(args.output)


if __name__ == "__main__":
    main()
