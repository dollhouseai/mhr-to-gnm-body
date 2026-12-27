# Fitting examples

Run these commands from the repository root with Python 3.10 or newer. Install the base requirements with `python -m pip install -r requirements.txt`. CPU is the default. The native fitter accepts `device="cuda:0"` when PyTorch has CUDA support.

## Start without any body model

```bash
python -m examples.check_weights
python -m examples.ankles
python -m examples.triangulate
python -m unittest discover -s tests -v
```

The [weight check](check_weights.py) verifies every [fitting checkpoint](../checkpoints/fitting/) and runs the crop encoder, photo ensembles and stereo models with synthetic measurements. It requires no body rig, RGB detector or downloads beyond the base packages.

The [ankle example](ankles.py) computes the rotation of the foot relative to its own shin. An ordinary high kick stays unchanged. An exaggerated 164° local yaw is limited to about 21°. The limits are rig constraints. An individual’s range of motion may differ.

The [two-camera example](triangulate.py) generates a moving 12-joint skeleton, two cameras, noisy detections and a noisy hip-relative pose. It reconstructs absolute 3D joint coordinates in metres. The printed error describes this synthetic example only.

## Prepare the body model

Follow the [CPU quickstart](../README.md#run-your-first-fit) once. [Google’s GNM Body 4.0 release](https://huggingface.co/google/gnm-v4/tree/main/v4_0) contains `gnm_body.npz`. The [converter](prepare_body.py) keeps the 88-joint deformation rig, including twist helpers, and looks up the identity components by region. Renaming the download alone leaves those fields missing.

If you already have the original file, run `python -m examples.prepare_body /path/to/gnm_body.npz`. It writes `assets/gnm_body_v4_static.npz`. You can point the examples to a prepared file elsewhere with `--static-npz`.

## Replay three recorded detections

![Body and foot detections beside their fitted native GNM meshes](fits.png)

Run the three fits with the prepared rig. The same command works on CPU without detector weights.

```bash
python -m examples.fit_samples --static-npz assets/gnm_body_v4_static.npz
```

[The script](fit_samples.py) writes one NPZ per pose under `outputs/samples/`. [The inputs](observations.json) are rounded detector outputs and estimated poses from COCO val2017 images [367818](https://cocodataset.org/#explore?id=367818), [97924](https://cocodataset.org/#explore?id=97924) and [345466](https://cocodataset.org/#explore?id=345466). They contain 12 ViTPose body points, six RTMW toe and heel points, a box derived from the body detections, and our estimated relative 3D joints and 14 starting rotations. No source photos, face observations, personal identity coefficients or model weights are in the example data.

The preview uses the neutral body shape. The pixel residual is the mean distance from 12 projected joints to the same detections used by the fit. It measures agreement with those detections. A low residual can coexist with incorrect depth or a poor silhouette.

### Export a mesh

To inspect a pose in Blender, export one frame as a Wavefront OBJ. Run this Python block after the three sample fits. You can also use the output of the photo, stereo or MHR examples.

```python
from pathlib import Path
import numpy as np

source = Path("outputs/samples/367818.npz")
with np.load(source) as mesh, source.with_suffix(".obj").open("w") as obj:
    np.savetxt(obj, mesh["verts_posed"][0], fmt="v %.7f %.7f %.7f")
    np.savetxt(obj, mesh["triangles"] + 1, fmt="f %d %d %d")
```

In Blender, choose **File → Import → Wavefront (.obj)** and select `outputs/samples/367818.obj`. The OBJ stores one posed surface. Keep the NPZ to retain the editable identity, rotations and translation.

## Fit an RGB photo

Provide a local RTMW WholeBody ONNX export that accepts 288 × 384 RGB crops and returns two SimCC tensors of shape `(1,133,576)` and `(1,133,768)`. The optional GNM head predictor has separate dependencies. The landmark and mesh paths work without it.

```bash
python -m pip install onnxruntime
python -m examples.fit_image photo.jpg --box 90 75 130 330 \
    --detector assets/whole.onnx --mask foreground.png --output outputs/person.npz
```

Use an original-pixel box in left, top, width, height order. Omit `--mask` to skip silhouette fitting. A mask is an 8-bit grayscale image on the original pixel grid with foreground values at least 128. Include only the selected person where possible.

To refine an existing MHR transfer, add `--transfer outputs/gnm_body_output.npz --frame 0`. The [image example](fit_image.py) reads the shared identity and the requested frame's rotations from [zeroshot_infer](../src/zeroshot_infer.py). Express that pose in the same camera orientation as the image. The fitter estimates camera translation again.

### Trained photo fitting

Add `--trained` for the bundled GNM crop encoder. It runs offline after setup. In addition to the [prepared body](#prepare-the-body-model), it uses two local detectors.

| Source | Place in this repository |
| --- | --- |
| [ViTPose++ Large](https://huggingface.co/usyd-community/vitpose-plus-large/tree/main) | Put `config.json`, `preprocessor_config.json` and `model.safetensors` in `assets/vitpose-plus-large/` |
| [RTMW WholeBody, 384 × 288 ONNX archive](https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip) | Extract `end2end.onnx` as `assets/whole.onnx` |

Try the [bundled skier](photos/README.md#han) without any foreground mask or head models.

```bash
python -m pip install onnxruntime torchvision transformers
python -m examples.fit_image examples/photos/han.jpg --trained \
    --box 281 45 219 347 --output outputs/skier.npz
```

The encoder combines a small RGB crop with the predicted joints and features from layers 12, 18 and 24 of the same ViTPose++ pass. It learned from cached SAM features and optical motion capture during [training](../checkpoints/fitting/#training-sources-and-use). For comparison only, add `--backbone assets/sam-3d-body/model.ckpt --dinov3-source assets/dinov3` to use the original [SAM 3D Body DINOv3](https://huggingface.co/facebook/sam-3d-body-dinov3) backbone with trusted local [DINOv3 code](https://github.com/facebookresearch/dinov3). Neither path runs the SAM pose decoder. The RGB example was tested with Python 3.12, PyTorch 2.13, torchvision 0.28, Transformers 5.16.1 and ONNX Runtime 1.23.2.

For repeated photos, reuse the encoder and fitter. The optional `whole`, `mask` and `head` arguments also work with cached features.

```python
import numpy as np
from PIL import Image
from src.fitting import WholeBody
from src.fitting.trained import ImageEncoder, TrainedFitter

rgb = np.array(Image.open("examples/photos/han.jpg").convert("RGB"))
box = [281, 45, 219, 347]
encoder = ImageEncoder("assets/vitpose-plus-large")
detector = WholeBody("assets/whole.onnx")
fitter = TrainedFitter("assets/gnm_body_v4_static.npz")
measurements = encoder(rgb, box)
result = fitter.fit_photo(**measurements, whole=detector(rgb, box), mesh=True)
```

`measurements` holds the 12 ViTPose joint detections `points`, a pooled 1024-element `feature` vector, 13 image `tokens` of width 1280, `size` and `box`. To measure expression directly from RGB, configure `head_assets` on the fitter and use `fitter.from_image(rgb, box, detector, encoder=encoder, mesh=True)`.

### Single-photo pose and image alignment

The trained photo fitter retries ambiguous knee assignments, severe knee or ankle reprojection errors, and nearly coincident ankles when WholeBody observations are available. It checks heel and toe evidence and tests both depth orders for overlapping shins. Hidden limbs and contact with objects can still be ambiguous.

For overlays, add `--overlay` to the trained image command or use `TrainedFitter(overlay=True)`. This relaxes the learned depth prior to match image landmarks more closely. Keep the default for 3D use. In a 216-view check on REHAB24-6, the overlay setting increased hip-relative joint error from 68.56 to 77.31 mm.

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

Install [GNM Prediction](https://github.com/google/GNM/blob/main/gnm/prediction/README.md#installation) with its TFLite backend. We used Python 3.12 for this example. Download the following files and build the head-to-body map once.

| Google model | Local destination |
| --- | --- |
| [GLR small](https://huggingface.co/google/glr-v4/tree/main/v4_0/tflite/glr_head_small) | `assets/head/edge_xxs/` with `metadata.json` and `model.tflite` |
| [GMR](https://huggingface.co/google/gmr-v4/tree/main/v4_0/tflite/gmr_head) | `assets/head/vit_large/` with `metadata.json` and `model.tflite` |
| [GNM Head 4.0](https://huggingface.co/google/gnm-v4/tree/main/v4_0) | `assets/head/gnm_head.npz` |

```bash
python -c 'from src.fitting import build_head_map; build_head_map("assets/head", "assets/gnm_body_v4_static.npz")'
python -m examples.fit_image examples/photos/waypoint.jpg --trained \
    --box 188 4 220 629 --head-assets assets/head --output outputs/portrait.npz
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

### Trained stereo fitting

```bash
python -m examples.fit_stereo track.npz --trained --layout mads19 --output outputs/trained_stereo.npz
```

For a clip with RGB frames, store `rgb` as uint8 with shape `(12, 2, H, W, 3)` together with `boxes`, `masks`, `R`, `T`, `K` and `D` in the archive. The CLI measures the person in each view and estimates pose and identity. Use `--vitpose` and `--detector` as for photos. Add `--head-assets` to measure expressions. In Python, reuse the detector, encoder and fitter from the photo example.

```python
result = fitter.from_stereo(rgb, boxes, R, T, K, D, masks=masks,
                            detector=detector, encoder=encoder, mesh=True)
```

For cached input, omit `rgb`. Supply `whole`, `size` and `points` from the table in addition to the boxes, masks and camera arrays. Add `feature` with shape `(12, 2, 1024)` and `tokens` with shape `(12, 2, 13, 1280)` from the photo encoder. The Python API also accepts precomputed `heads` via `fit_stereo`.

The layout selects the learned marker convention. Use `mads15` for the MADS martial arts setup or `mads19` for dance and sports. Both return the same 12 anatomical joints. For REHAB24-6, `TrainedFitter(exclude=participant)` selects a [motion filter fold](../checkpoints/fitting/#choosing-a-checkpoint). A cross-person evaluation also needs image features from an encoder that excluded that participant. The bundled encoder uses all nine training participants.

### Paired RGB calibration

For MADS-style captures, use the same stereo inputs with `--paired` or construct `TrainedFitter(paired=True)`. The flag selects trained fitting automatically.

```bash
python -m examples.fit_stereo track.npz --paired --layout mads19 --output outputs/paired.npz
```

This mode estimates the body directly from two calibrated RGB views, uses disagreement between the two keypoint detectors, and distributes shoe clearance over the hips, knees and ankles before refining the feet. It assumes metres, positive Y up and a floor at Y = 0. It accepts head and expression observations with the same interface. No SAM checkpoint is needed.

Use the default stereo model for REHAB24-6. See the [evaluation notes](#evaluation-notes) for the comparison with the paired option and SAM V7.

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

### Trained models

**Photos.** On the 224 COCO boxes outside the visual review group, the trained fitter reached 88.20% PCK at 5%. The [overlay option](#single-photo-pose-and-image-alignment) reached 89.88% but increased 3D error in a separate single-camera check. Use the default for 3D work.

**Stereo.** We scored 12 joints on 720 synchronized frame pairs from two MADS windows, using the [calibration fold](../checkpoints/fitting/#choosing-a-checkpoint) that excluded each of the five test participants in turn. Running `--paired` without a fold uses all five people. SAM V7 refers to our retrained comparison model.

| Mean joint error | GNM paired | SAM V7 | People with lower error for GNM |
| --- | ---: | ---: | ---: |
| World coordinates | 63.70 mm | 65.13 mm | 4 of 5 |
| Relative to the hip midpoint | 61.43 mm | 62.52 mm | 2 of 5 |

The 95% bootstrap intervals over people for the difference in mean error include zero in both cases. On 108 REHAB24-6 frames the default stereo model averaged 61.27 mm in world space and 59.92 mm hip-relative. The paired option averaged 62.03 mm and 61.36 mm respectively.

### Geometric baseline

These are development checks for the default geometric fitter with the RTMW detector and no transferred pose. The three illustrated replays above use additional 3D priors and are separate from these checks.

| Input group | People or boxes | PCK at 5% |
| --- | ---: | ---: |
| Visual review, both ankles labelled | 32 | 92.1% |
| Remaining evaluation photos, both ankles labelled | 114 | 89.5% |
| Remaining evaluation photos, one or both ankle labels missing | 110 | 78.4% |
| All remaining evaluation photos | 224 | 84.1% |

The photo check used an existing 256-box COCO val2017 subset with one fixed person box per image. We sampled the review group with seed 20261227 and used it during development. It included foreground masks and optional face tracking. We then evaluated the other 224 boxes from RGB with no masks or head tracking. The detector ran inside each supplied box. PCK is the fraction of labelled joints within 5% of the longer box side, averaged per person over the 12 limb joints. Occluded but labelled joints count. Neither PCK nor the demo residual measures silhouette agreement or absolute depth.

For a separate stereo check, we used cameras 17 and 18 on nine REHAB24-6 participants, one synchronized 12-frame window each. The fitter used whole-body landmarks, foreground masks and native head observations. Camera calibration came from correspondences outside the scored windows. Across 108 frames the mean Euclidean error on 12 joints was **58.5 mm** in world coordinates and **64.8 mm** after subtracting each pose's hip midpoint. No rotation or scale alignment was applied. This small sample includes one difficult table push-up. It does not establish a general ranking against other trackers.

### Earlier encoder comparison

We also compared the two trained RGB paths with the downstream GNM networks held fixed. The new encoder received additional optical supervision. Each stereo test excluded the subject from both the motion filter and the new encoder. The reported stereo results use those research folds, while the bundled encoder and default motion filter include all training subjects.

| Development check | Original SAM backbone | GNM crop encoder |
| --- | ---: | ---: |
| 32 review photos, PCK at 5% | 93.16% | 92.90% |
| 108 stereo frames, world error | 60.49 mm | 61.27 mm |
| 108 stereo frames, hip-relative error | 59.21 mm | 59.92 mm |

An independent-camera test with fixed boxes and no masks or temporal fitting gave 89.26 mm and 68.85 mm hip-relative error respectively on 1,008 REHAB24-6 images. On 1,440 MADS development images the same change increased error from 123.73 mm to 127.45 mm. These comparisons isolate changes to GNM image features and training. They do not evaluate the complete SAM tracker.

Cropped torsos, crossed legs, self-occlusion and poor person masks remain difficult. Shin-relative ankle limits constrain the exported angles. Feet can still miss the floor or point the wrong way in depth.
