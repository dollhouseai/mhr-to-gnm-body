# Fitting examples

Run these commands from the repository root with Python 3.10 or newer. Install the base requirements with `python -m pip install -r requirements.txt`. CPU is the default. The native fitter accepts `device="cuda:0"` when PyTorch has CUDA support.

## Start without any body model

```bash
python -m examples.ankles
python -m examples.triangulate
python -m unittest discover -s tests -v
```

The [ankle example](ankles.py) computes the rotation of the foot relative to its own shin. An ordinary high kick stays unchanged. An exaggerated 164° local yaw is limited to about 21°. The limits are rig constraints. An individual’s range of motion may differ.

The [two-camera example](triangulate.py) generates a moving 12-joint skeleton, two cameras, noisy detections and a noisy hip-relative pose. It reconstructs absolute 3D joint coordinates in metres. The printed error describes this synthetic example only.

## Replay three recorded detections

![Body and foot detections beside their fitted native GNM meshes](fits.png)

Place your GNM Body V4 static archive at `assets/gnm_body_v4_static.npz` or supply its location explicitly.

```bash
python -m examples.fit_samples --static-npz assets/gnm_body_v4_static.npz
```

[The script](fit_samples.py) writes one NPZ per pose under `outputs/samples/`. [The inputs](observations.json) are rounded detector outputs and estimated poses from COCO val2017 images [367818](https://cocodataset.org/#explore?id=367818), [97924](https://cocodataset.org/#explore?id=97924) and [345466](https://cocodataset.org/#explore?id=345466). They contain 12 ViTPose body points, six RTMW toe and heel points, a box derived from the body detections, and our estimated relative 3D joints and 14 starting rotations. No source photos, face observations, personal identity coefficients or model weights are in the example data.

The preview uses the neutral body shape. The pixel residual is the mean distance from 12 projected joints to the same detections used by the fit. It measures agreement with those detections. A low residual can coexist with incorrect depth or a poor silhouette.

## Fit an RGB photo

Provide a local RTMW WholeBody ONNX export that accepts 288 × 384 RGB crops and returns two SimCC tensors of shape `(1,133,576)` and `(1,133,768)`. The optional GNM head predictor has separate dependencies. The landmark and mesh paths work without it.

```bash
python -m pip install onnxruntime
python -m examples.fit_image photo.jpg --box 90 75 130 330 \
    --detector assets/whole.onnx --mask foreground.png --output outputs/person.npz
```

Use an original-pixel box in left, top, width, height order. Omit `--mask` to skip silhouette fitting. A mask is an 8-bit grayscale image on the original pixel grid with foreground values at least 128. Include only the selected person where possible.

To refine an existing MHR transfer, add `--transfer outputs/gnm_body_output.npz --frame 0`. The [image example](fit_image.py) reads the shared identity and the requested frame's rotations from [zeroshot_infer](../src/zeroshot_infer.py). Express that pose in the same camera orientation as the image. The fitter estimates camera translation again.

### Use your own measurements

```python
import numpy as np
from src.fitting import GNMFitter, transfer_prior

fitter = GNMFitter("assets/gnm_body_v4_static.npz")
with np.load("outputs/gnm_body_output.npz") as transfer:
    prior = transfer_prior(transfer, frame=0)

# points has shape (12, 3) with pixel x, pixel y, confidence.
points = np.load("points.npy")
fit = fitter.fit_photo(points, size=(640, 427), box=(90, 75, 130, 330), mesh=True, **prior)
vertices_cv = fit["verts_posed"] * [1, -1, -1] + fit["cam_t"][:, None]
```

Use left then right for each pair in shoulder, elbow, wrist, hip, knee and ankle order. Scores range from 0 to 1. A zero excludes a point from the photo solve. Supply finite coordinates and at least three visible joints. The fitter estimates focal length from the image diagonal and places the principal point at the image centre. A photo alone cannot establish absolute metric depth.

Omit the prior to compare 16 starting poses. Optional inputs include `xyz` with 12 camera-space joint positions in metres, `whole` with all 133 RTMW detections and their original SimCC peaks, and `mask`. Raw RTMW scores use a different scale from normalized body confidences. To reuse a third-party detector, adapt the scores or supply normalized body points separately.

### Optional expression and gaze

Use a compatible Google GNM prediction runtime with its TFLite backend. Place the official dense landmark and GMR directories at `assets/head/edge_xxs/` and `assets/head/vit_large/`, and the matching V4 head archive at `assets/head/gnm_head.npz`. Generate the head-to-body map locally once.

```bash
python -c 'from src.fitting import build_head_map; build_head_map("assets/head", "assets/gnm_body_v4_static.npz")'
python -m examples.fit_image photo.jpg --box 90 75 130 330 --head-assets assets/head
```

This path measures the head from RGB independently of MHR. When a face is too small, obscured or pointing away, the fit can retain a neutral expression. Check `valid` before consuming `expression`. Face and gaze fields are optional when head tracking is disabled.

## Fit a calibrated stereo sequence

```bash
python -m examples.fit_stereo track.npz --output outputs/track_fit.npz
```

[The stereo example](fit_stereo.py) expects two fixed synchronized cameras observing one person for 12 consecutive frames. Both views must share the same resolution. The world has positive Y up and the support plane at Y = 0 metres. A misaligned floor can bias the contact solve. Supply arrays in frame-first, then camera order.

| Input | Shape | Meaning |
| --- | --- | --- |
| `whole` | (12, 2, 133, 3) | RTMW pixel coordinates and raw SimCC peaks |
| `size` | (2,) | Width, height in pixels |
| `boxes` | (12, 2, 4) | Original-pixel xywh per camera and frame |
| `R`, `T` | (2, 3, 3), (2, 3) | OpenCV world-to-camera rotation and translation in metres |
| `K`, `D` | (2, 3, 3), (2, 5) | Intrinsics and distortion in k1, k2, p1, p2, k3 order |
| `masks` | (12, 2, H, W) | Optional uint8 foreground mattes |
| `points` | (12, 2, 12, 3) | Optional second detector with normalized scores |
| `rotations` | (12, 2, 64, 3) | Optional native local pose in each view |
| `coefficients` | (169,) | Optional shared body prior |

Use `GNMFitter.fit_stereo(..., heads=observations)` to supply native head measurements. `HeadTracker.track` accepts camera-first RGB and face landmarks and returns frame-first measurements ready for the fitter.

## Read the outputs

All outputs retain a frame dimension. Each example writes triangles alongside the fitted arrays. The API includes `verts_posed` when `mesh=True`.

| Output | Interpretation |
| --- | --- |
| `coefficients`, `gnm_body_identity` | 169 body parameters and the expanded native identity |
| `rotations`, `translation` | 64 bone-aligned local axis-angle vectors in radians and the native root-centering offset |
| `verts_posed`, `joints_posed` | Root-centred native mesh and joints in metres |
| `cam_t`, `keypoints` | First-camera translation and 12 projected joints in pixels |
| `joints`, `views_xy` | 12 placed joints in world space and projections into each camera |
| `contact` | Stereo toe and heel support estimates for each foot |
| `face_id`, `expression`, `valid` | Optional native face identity, 383 expression coefficients and confidence gate |

For stereo, convert first-camera vertices to world coordinates with `(vertices_cv - T[0]) @ R[0]`. For a photo, the camera centre is the world origin and native Y points up. Use the example above to obtain OpenCV coordinates.

## Evaluation notes

These are development checks for the first-party fitter with the RTMW detector and no transferred pose. The three illustrated replays above use additional 3D priors and are separate from these checks.

| Input group | People or boxes | PCK at 5% |
| --- | ---: | ---: |
| Visual review, both ankles labelled | 32 | 92.1% |
| Remaining evaluation photos, both ankles labelled | 114 | 89.5% |
| Remaining evaluation photos, one or both ankle labels missing | 110 | 78.4% |
| All remaining evaluation photos | 224 | 84.1% |

The photo check used an existing 256-box COCO val2017 subset with one fixed person box per image. We sampled the review group with seed 20261227 and used it during development. It included foreground masks and optional face tracking. We then evaluated the other 224 boxes from RGB with no masks or head tracking. The detector ran inside each supplied box. PCK is the fraction of labelled joints within 5% of the longer box side, averaged per person over the 12 limb joints. Occluded but labelled joints count. Neither PCK nor the demo residual measures silhouette agreement or absolute depth.

For a separate stereo check, we used cameras 17 and 18 on nine REHAB24-6 participants, one synchronized 12-frame window each. The fitter used whole-body landmarks, foreground masks and native head observations. Camera calibration came from correspondences outside the scored windows. Across 108 frames the mean Euclidean error on 12 joints was **58.5 mm** in world coordinates and **64.8 mm** after subtracting each pose's hip midpoint. No rotation or scale alignment was applied. This small sample includes one difficult table push-up. It does not establish a general ranking against other trackers.

Cropped torsos, crossed legs, self-occlusion and poor person masks remain difficult. Shin-relative ankle limits constrain the exported angles. Feet can still miss the floor or point the wrong way in depth.
