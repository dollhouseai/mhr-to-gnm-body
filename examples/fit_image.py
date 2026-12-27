"""Fit a person in an RGB photo, optionally starting from an MHR transfer."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.fitting import GNMFitter, WholeBody, transfer_prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--box", nargs=4, type=float, required=True, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--mask", type=Path, help="Full-resolution 8-bit foreground mask")
    parser.add_argument("--transfer", type=Path, help="Archive created by src.zeroshot_infer")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--detector", type=Path, default=Path("assets/whole.onnx"))
    parser.add_argument("--static-npz", type=Path, default=Path("assets/gnm_body_v4_static.npz"))
    parser.add_argument("--head-assets", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/photo.npz"))
    args = parser.parse_args()
    with Image.open(args.image) as im:
        rgb = np.asarray(im.convert("RGB"))
    mask = None
    if args.mask:
        with Image.open(args.mask) as im:
            mask = np.asarray(im.convert("L"))
    prior = {}
    if args.transfer:
        with np.load(args.transfer) as f:
            prior = transfer_prior(f, args.frame)
    model = GNMFitter(args.static_npz, device=args.device, head_assets=args.head_assets)
    result = model.from_image(rgb, args.box, WholeBody(args.detector), mask=mask, mesh=True, **prior)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result, triangles=model.rig.g.triangles)
    print(args.output)


if __name__ == "__main__":
    main()
