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
    initializer = parser.add_mutually_exclusive_group()
    initializer.add_argument("--transfer", type=Path, help="Archive created by src.zeroshot_infer")
    initializer.add_argument(
        "--trained", action="store_true", help="Use the shipped learned pose and depth weights"
    )
    parser.add_argument("--vitpose", type=Path, default=Path("assets/vitpose-plus-large"))
    parser.add_argument(
        "--backbone", type=Path, help="Optional SAM 3D Body checkpoint to run the reference encoder"
    )
    parser.add_argument("--dinov3-source", type=Path, help="Local DINOv3 source for the reference encoder")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--detector", type=Path, default=Path("assets/whole.onnx"))
    parser.add_argument("--static-npz", type=Path, default=Path("assets/gnm_body_v4_static.npz"))
    parser.add_argument("--head-assets", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs/photo.npz"))
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Favor image alignment over monocular depth in a trained photo fit",
    )
    args = parser.parse_args()
    if args.overlay:
        if args.transfer:
            parser.error("--overlay cannot be combined with --transfer")
        args.trained = True
    if args.dinov3_source is not None and args.backbone is None:
        parser.error("--dinov3-source requires --backbone")
    if args.backbone is not None and not args.trained:
        parser.error("--backbone requires --trained")
    with Image.open(args.image) as im:
        rgb = np.array(im.convert("RGB"))
    mask = None
    if args.mask:
        with Image.open(args.mask) as im:
            mask = np.asarray(im.convert("L"))
    prior = {}
    if args.transfer:
        with np.load(args.transfer) as f:
            prior = transfer_prior(f, args.frame)
    if args.trained:
        from src.fitting.trained import ImageEncoder, TrainedFitter

        model = TrainedFitter(
            args.static_npz, device=args.device, head_assets=args.head_assets, overlay=args.overlay
        )
        prior["encoder"] = ImageEncoder(
            args.vitpose, args.backbone, dinov3_source=args.dinov3_source, device=args.device
        )
    else:
        model = GNMFitter(args.static_npz, device=args.device, head_assets=args.head_assets)
    result = model.from_image(rgb, args.box, WholeBody(args.detector), mask=mask, mesh=True, **prior)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result, triangles=model.rig.g.triangles)
    print(args.output)


if __name__ == "__main__":
    main()
