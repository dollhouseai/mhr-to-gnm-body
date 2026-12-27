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
    parser.add_argument("--trained", action="store_true", help="Use the trained image and motion models")
    parser.add_argument(
        "--paired", action="store_true", help="Use paired RGB calibration and floor-aware leg fitting"
    )
    parser.add_argument("--layout", choices=("mads15", "mads19"), default="mads19")
    parser.add_argument("--vitpose", type=Path, default=Path("assets/vitpose-plus-large"))
    parser.add_argument("--detector", type=Path, default=Path("assets/whole.onnx"))
    parser.add_argument("--head-assets", type=Path, help="Enable expression tracking on a trained RGB clip")
    args = parser.parse_args()
    if args.paired:
        args.trained = True

    with np.load(args.clip) as f:
        cameras = {k: f[k] for k in ("R", "T", "K", "D")}
        inputs = dict(**cameras, boxes=f["boxes"])
        raw = args.trained and "rgb" in f
        if args.head_assets and not raw:
            parser.error("--head-assets requires --trained and an RGB clip")
        if args.trained:
            from src.fitting.trained import TrainedFitter

            keys = ("masks", "rgb") if raw else ("masks", "whole", "size", "points", "feature", "tokens")
            missing = [k for k in keys if k not in f]
            if missing:
                parser.error("Missing trained inputs " + ", ".join(missing))
            inputs.update({k: f[k] for k in keys}, layout=args.layout)
            model = TrainedFitter(
                args.static_npz, device=args.device, head_assets=args.head_assets, paired=args.paired
            )
        else:
            inputs.update(whole=f["whole"], size=f["size"])
            inputs.update({k: f[k] for k in ("masks", "points", "rotations", "coefficients") if k in f})
            model = GNMFitter(args.static_npz, device=args.device)
    if raw:
        from src.fitting import WholeBody
        from src.fitting.trained import ImageEncoder

        encoder = ImageEncoder(args.vitpose, device=args.device)
        result = model.from_stereo(**inputs, detector=WholeBody(args.detector), encoder=encoder, mesh=True)
    else:
        result = model.fit_stereo(**inputs, mesh=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result, **cameras, triangles=model.rig.g.triangles)
    print(args.output)


if __name__ == "__main__":
    main()
