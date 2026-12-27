# Transferring an MHR performance

[See the motion comparison](../README.md) · [Python API](#python-api) · [Benchmarks](#benchmarks) · [Training](#training)

Use this path if you already have MHR parameters. It computes one GNM identity and transfers every pose in a single batch. No photos, per-frame optimization or learned vertex offsets are required. For a camera-based refinement of an existing transfer, see [fitting from RGB](../examples/README.md#fit-an-rgb-photo).

## Input and output

Run from the repository root with the [base dependencies](../requirements.txt) installed. Obtain the [MHR TorchScript rig](https://github.com/facebookresearch/MHR) and [GNM Body V4 model](https://huggingface.co/google/gnm-v4/tree/main/v4_0) under their respective licenses. [Prepare the static archive](../examples/README.md#prepare-the-body-model) before inference. The following paths are the defaults. Use `--device cpu` to override automatic CUDA selection.

```bash
python -m src.zeroshot_infer \
  --input-npz motion.npz --output-npz outputs/gnm.npz \
  --mhr-pt assets/mhr_model.pt --static-npz assets/gnm_body_v4_static.npz \
  --model-dir checkpoints
```

For a clip of `T` frames, supply **one** of these layouts in `motion.npz`.

| Layout | Shared shape | Motion and scale |
| --- | --- | --- |
| Packed | `shape` (45,) | `mhr_params` (T, 204), pose first and scale last |
| Split | `shape` (45,) | `pose_130` (T, 130) and `scale_74` (74,) |

The CLI also accepts `canonical_shape`. When the shape or scale has a frame dimension, it uses the first row for the whole clip. Use a separate file per person. The transfer reads the root transform in the MHR parameters. It does not apply additional camera or world transforms stored in the archive.

| Output in `outputs/gnm.npz` | Shape | Meaning |
| --- | --- | --- |
| `z_skel`, `id_body`, `id_hand` | (61,), (100,), (8,) | Shared skeleton, body and hand coefficients |
| `gnm_body_identity` | (352,) | Expanded native identity for the V4 rig |
| `canonical_verts`, `canonical_joints` | (37105, 3), (64, 3) | Bind pose in metres |
| `gnm_body_rotations` | (T, 64, 3) | Bone-aligned local axis-angle vectors in radians |
| `gnm_body_translation` | (T, 3) | Per-frame translation in metres |
| `verts_posed`, `joints_posed` | (T, 37105, 3), (T, 64, 3) | Skinned surface and joints in metres |
| `triangles` | (74000, 3) | Zero-based mesh indices shared across frames |

The [photo and stereo outputs](../examples/README.md#read-the-outputs) use different coordinate conventions and field names.

## Python API

Load the networks once and reuse them across clips. This example reads the packed layout. If you have a synchronized [GNM facial performance](../examples/README.md#optional-expression-and-gaze), pass its native `(T, 383)` tensor as `expr_gnm`. The MHR transfer leaves facial expression neutral by default.

```python
from pathlib import Path

import numpy as np
import torch

from src import GNMBodyV4Torch, MHR2GNMIdentityNet, MHR2GNMPoseNet
from src.mhr_to_gnm_model import get_mhr_joint_names
from src.zeroshot_infer import transfer_mhr_to_gnm_zeroshot

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
body = GNMBodyV4Torch(Path("assets/gnm_body_v4_static.npz"), device)
mhr = torch.jit.load("assets/mhr_model.pt", map_location=device).eval()
joints = {name: i for i, name in enumerate(get_mhr_joint_names(mhr))}
weights = Path("checkpoints")

def tensor(values):
    return torch.as_tensor(values, device=device, dtype=torch.float32)

with np.load(weights / "mhr_gnm_correspondence.npz") as data:
    rest = tensor(data["mhr_apose_130"])

id_ck = torch.load(weights / "mhr2gnm_identity.pt", map_location=device, weights_only=True)
identity = MHR2GNMIdentityNet(id_ck["in_dim"], id_ck["hidden"], id_ck["n_blocks"]).to(device).eval()
identity.load_state_dict(id_ck["state_dict"])

pose_ck = torch.load(weights / "mhr2gnm_pose.pt", map_location=device, weights_only=True)
pose = MHR2GNMPoseNet(pose_ck["body_in_dim"], pose_ck["hand_in_dim"], body.joint_names).to(device).eval()
pose.load_state_dict(pose_ck["state_dict"])

with np.load("motion.npz") as clip:
    shape = tensor(clip["shape"] if "shape" in clip else clip["canonical_shape"])
    params = tensor(clip["mhr_params"])

result = transfer_mhr_to_gnm_zeroshot(
    shape.reshape(-1, 45)[0], params[:, :130], params[0, 130:204],
    body, mhr, identity, pose, rest, pose_ck["R_mhr_root_rest"], joints,
)
print(result["verts_posed"].shape)
```

The [inference function](../src/zeroshot_infer.py) returns tensors. The CLI adds `body.triangles` when saving the archive.

## How the rigs line up

MHR has 127 joints and 18,439 vertices. GNM Body V4 has 64 control joints and 37,105 vertices. A joint with the same name on both rigs can sit in a different place. The training code uses surface correspondences, bone directions and a subset of matching landmarks.

| Network | Inputs | Prediction |
| --- | --- | --- |
| Identity | 45 shape values, 74 scales and 52 rest bone lengths | 61 skeleton, 100 body and 8 hand coefficients |
| Body | 296 features in the root frame | 22 rotations and a translation residual |
| Left and right hands | 252 features per wrist, normalized by palm length | 15 rotations per hand |

The body network predicts a rotation relative to the root. It recovers the global hip rotation as `R_glob @ R_hips_delta` and rotates the translation residual by the same `R_glob`. The two hand networks operate in wrist coordinates, so a turn of the arm does not require learning the same grip again. The [GNM implementation](../src/gnm_body_torch.py) handles twist and linear blend skinning.

Four details matter when changing the [training losses](../src/mhr_to_gnm_model.py).

- **Spine.** The GNM spine landmarks sit about 107 mm lower on the templates even though the hip-to-neck lengths agree. Forcing `spine_1` through `spine_3` onto the MHR landmarks distorts the torso. The loss uses the torso surface, the hip-to-neck and neck-to-head directions, and a penalty on opposing rotations along the spine.
- **Thumb.** MHR has two nearby joints at the base. Map GNM `thumb_1` through `thumb_4` to MHR `thumb0`, `thumb2`, `thumb3` and `thumb_null`, respectively. Skipping `thumb1` puts the tip at the correct landmark.
- **Twist.** Local Z follows the bone. Two poses can agree at the fingertips and still differ in axial twist. The loss penalizes excess finger, elbow and knee twist, off-axis finger bending and opposing neck and head rotations.
- **Symmetry.** Some high-index identity modes can absorb small pose errors as permanent body asymmetry. Training measures each mode’s mirror asymmetry and weights its penalty by `(1 + 3.5 * asym_k) * (1 + (k / 16)^2)`. Mirror and Laplacian losses also act on the bind mesh.

## Benchmarks

The v1.0.0 measurements describe different stages. The template values measure **one neutral registration**. The posed-surface values measure how closely the transferred mesh follows MHR when the subject moves. Neither measures tracking accuracy from RGB.

| Measurement | Reported result |
| --- | ---: |
| Neutral registration, median over 19,284 correspondences | 0.42 mm |
| Neutral registration, range of the ten per-finger medians | 0.13–0.21 mm |
| Posed body surface, median Chamfer distance | ~8–9 mm |
| Posed fingers, median Chamfer distance | ~1.9–2.2 mm |
| Mean finger twist around local Z | < 0.2° synthetic, < 1° on unseen subjects |

You can check the neutral registration directly from the bundled correspondence file.

```python
import numpy as np

with np.load("checkpoints/mhr_gnm_correspondence.npz") as data:
    mm = 1000 * data["template_dist_m"]
    fingers = [np.median(mm[data["part_id"] == part]) for part in range(7, 17)]
    print(f"Overall {np.median(mm):.2f} mm, fingers {min(fingers):.2f}–{max(fingers):.2f} mm")
```

The original GPU run reported about 5 ms for identity and a batch of 121 poses. The [CLI timer](../src/zeroshot_infer.py) excludes model loading and archive I/O. Hardware and batch size affect latency. The iterative RGB and stereo solvers run separately.

## Checkpoints

These files are included in [the repository](../checkpoints/) and the [v1.0.0 release](https://github.com/dollhouseai/mhr-to-gnm-body/releases/tag/v1.0.0). The [photo and stereo weights](../checkpoints/fitting/) are a separate bundle.

| File | Contents |
| --- | --- |
| `mhr_gnm_correspondence.npz` | Part labels, MHR triangle indices and barycentric weights, distances and the reference A-pose |
| `mhr2gnm_identity.pt` | Six residual blocks of width 512 and three identity heads |
| `mhr2gnm_pose.pt` | Body and finger networks plus the MHR rest root rotation |

<details>
<summary>Download the three files separately</summary>

```bash
mkdir -p checkpoints
base="https://github.com/dollhouseai/mhr-to-gnm-body/releases/download/v1.0.0"
for file in mhr_gnm_correspondence.npz mhr2gnm_identity.pt mhr2gnm_pose.pt
do
  curl -fL "$base/$file" -o "checkpoints/$file"
done
```

</details>

## Training

The released transfer networks trained on synthetic samples from the two rigs. Use a new directory to keep the shipped weights available for comparison. The commands below use the default rig paths and four GPUs for the two network stages.

```bash
mkdir -p outputs/retrained

python src/mhr_to_gnm_model.py build-correspondence \
  --model-dir outputs/retrained --device cuda:0

torchrun --nproc_per_node=4 src/mhr_to_gnm_model.py train-identity \
  --model-dir outputs/retrained --batch-size 48 --steps 1600 --lr 1.2e-3

torchrun --nproc_per_node=4 src/mhr_to_gnm_model.py train-pose \
  --model-dir outputs/retrained --batch-size 48 --steps 2400 --lr 1.0e-3
```

1. **Register the templates.** The script finds an MHR A-pose, separates 23 anatomical regions including all ten fingers, and temporarily deforms the mesh to find the nearest triangles. It stores barycentric coordinates for 19,284 exterior vertices below the head. The temporary deformation is discarded.
2. **Learn identity.** Four workers with 48 samples each produce 307,200 identities over 1,600 steps. A training-only network absorbs small differences in rest posture. Surface positions and normals, anatomical landmarks, bone lengths, symmetry and smoothness supervise the identity network.
3. **Learn pose.** Freeze identity and train on 460,800 poses across 2,400 steps. The sampler varies root orientation, limbs and gestures. The objective combines world-space surface fit, wrist-local hand surfaces, fingertip positions, 52 bone directions and rotation constraints. Both network stages use AdamW with cosine decay.

For a single GPU replace `torchrun --nproc_per_node=4` with `python`. This reduces the effective batch size. To try the result, add `--model-dir outputs/retrained` to the [transfer command](#input-and-output).
