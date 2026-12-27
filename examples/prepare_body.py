"""Convert Google's GNM Body 4.0 NPZ into the static archive used by the examples."""

import argparse
from pathlib import Path

import numpy as np


def static_arrays(model):
    if (str(model["variant"]), str(model["version"])) != ("body", "4.0"):
        raise ValueError("Expected Google's GNM Body 4.0 archive (v4_0/gnm_body.npz).")

    fields = (
        "template_vertex_positions",
        "vertex_identity_basis",
        "expression_basis",
        "template_joint_positions",
        "joint_identity_basis",
        "bone_aligned_template_joint_orientations",
        "skeletal_pca_mapping",
        "joint_parent_indices",
        "joint_names",
        "triangles",
        "vertex_group_names",
        "vertex_groups",
    )
    arrays = {name: model[name] for name in fields}
    # The top-level skinning_weights omit the 24 procedural twist joints.
    for name in ("control_joint_indices", "twist_driver_indices", "twist_fractions", "skinning_weights"):
        arrays[f"rig_{name}"] = model[f"deformation_rig/{name}"]

    names = model["identity_names"]
    for region, count in (
        ("skel", 61),
        ("body", 100),
        ("face", 100),
        ("teeth", 80),
        ("hand", 8),
        ("eyes", 3),
    ):
        indices = np.flatnonzero(np.char.startswith(names, region + "_"))
        if len(indices) != count:
            raise ValueError(f"Expected {count} {region} coefficients, found {len(indices)}.")
        arrays[f"idx_{region}"] = indices
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local v4_0/gnm_body.npz")
    parser.add_argument("--output", type=Path, default=Path("assets/gnm_body_v4_static.npz"))
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Supply a different output path to preserve the original model.")
    with np.load(args.source, allow_pickle=False) as model:
        arrays = static_arrays(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        np.savez_compressed(f, **arrays)
    print(args.output)


if __name__ == "__main__":
    main()
