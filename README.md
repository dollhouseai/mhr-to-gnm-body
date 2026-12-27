# MHR → GNM Body V4

Turn a [Meta MHR](https://github.com/facebookresearch/MHR) performance, a single photo or a stereo clip into an **editable [GNM Body V4](https://github.com/google/GNM/blob/main/gnm/shape/README_BODY.md) rig**. Keep one body shape across the take and animate the hands, face and body together.

![The same motion on the copper MHR mesh and teal GNM mesh, with a close-up of the right hand and its joint chains](docs/media/transfer.gif)

*Watch the right hand as the wrist turns. The transfer predicts three rotations per finger and keeps the same body proportions through the 121-frame take.*

[First fit](#run-your-first-fit) · [Photos](#fit-a-photo) · [Expressions](#expressions-on-the-same-mesh) · [MHR](#transfer-an-mhr-sequence) · [Stereo](#fit-a-stereo-clip) · [Weights](checkpoints/fitting/) · [Training](docs/transfer.md#training)

## Run your first fit

Start on CPU with Python 3.10 or newer. The clone includes the [transfer networks](docs/transfer.md#checkpoints) and [fitting weights](checkpoints/fitting/).

```bash
git clone https://github.com/dollhouseai/mhr-to-gnm-body.git
cd mhr-to-gnm-body
python -m pip install -r requirements.txt
python -m examples.check_weights
```

To fit [three recorded poses](examples/README.md#replay-three-recorded-detections) without any image detectors, download [Google’s body model](https://huggingface.co/google/gnm-v4/tree/main/v4_0) and [prepare the rig](examples/prepare_body.py) once.

```bash
mkdir -p assets
curl -fL https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_body.npz -o assets/gnm_body.npz
python -m examples.prepare_body assets/gnm_body.npz
python -m examples.fit_samples
```

Each file in `outputs/samples/` contains the mesh, pose and projected joints. [Open a mesh in Blender](examples/README.md#export-a-mesh) or try one of the included photos below.

## Fit a photo

![A skier in a red jacket, the fitted mesh projected into the photo, and two views of that same mesh](docs/media/skier-fit.jpg)

*The overlay projects the mesh back onto the skier. The side view shows the bend of both knees, estimated from this one photo. [Han by Nick J Webb](examples/photos/README.md#han)*

The [crop encoder](src/fitting/trained/vision.py) reuses features from ViTPose++ while RTMW locates the heels and toes. With [both detectors](examples/README.md#trained-photo-fitting) installed, the fitter runs offline **without a SAM checkpoint or MHR input**.

For the full example, set up the [head models](examples/README.md#optional-expression-and-gaze) too. Omit `--head-assets assets/head` for a body-only fit.

```bash
python -m pip install onnxruntime torchvision transformers
python -m examples.fit_image examples/photos/han.jpg --trained \
  --box 281 45 219 347 --head-assets assets/head --output outputs/skier.npz
```

To try your own photo, replace the filename and set `--box` to the person’s left edge, top edge, width and height in pixels.

### Expressions on the same mesh

![A smiling person beside the projected body, a rotated view, and a close-up of the fitted smile](docs/media/portrait-fit.jpg)

*The smile and teeth in the close-up belong to the full-body mesh. [San Francisco Waypoint 2013 by nan palmero](examples/photos/README.md#san-francisco-waypoint-2013)*

The [head tracker](src/fitting/head.py) reads expression and gaze directly from the photo. For an MHR sequence, you can [supply these expressions separately](docs/transfer.md#python-api) alongside the body motion.

```bash
python -m examples.fit_image examples/photos/waypoint.jpg --trained \
  --box 188 4 220 629 --head-assets assets/head --output outputs/portrait.npz
```

Check `valid` before using the 383 expression coefficients. A small or obscured face can leave the expression neutral.

## Transfer an MHR sequence

Add [Meta’s TorchScript rig](https://github.com/facebookresearch/MHR) at `assets/mhr_model.pt`. Supply `shape` with 45 values and `mhr_params` with 204 values per frame in `motion.npz`. The [transfer API](docs/transfer.md#input-and-output) also accepts separate pose and scale arrays.

```bash
python -m src.zeroshot_infer --input-npz motion.npz --output-npz outputs/gnm.npz
```

The network computes shape once in a fixed rest pose. It then predicts body motion relative to the root and finger motion relative to each wrist. GNM’s twist rig and skinning produce the **37,105-vertex mesh** directly from those controls. You can edit the pose or add expressions without a separate mesh correction.

```python
import numpy as np

with np.load("outputs/gnm.npz") as clip:
    identity = clip["gnm_body_identity"]      # Shared across the clip
    pose = clip["gnm_body_rotations"]         # (frames, 64, 3), axis-angle in radians
    vertices = clip["verts_posed"]            # (frames, 37105, 3), metres
```

## Fit a stereo clip

With two synchronized cameras, you can place the body in world coordinates and estimate when each heel or toe touches the ground. Pack 12 frame pairs, person boxes, masks and calibration into [a stereo track](examples/README.md#trained-stereo-fitting).

```bash
python -m examples.fit_stereo track.npz --trained --output outputs/track.npz
```

The [output](examples/README.md#read-the-outputs) contains a shared identity, world-space joints in metres and their projections into both cameras. For MADS captures, try [`--paired`](examples/README.md#paired-rgb-calibration). See [how the models compare](examples/README.md#evaluation-notes) on COCO, MADS and REHAB24-6.

## License

The [MIT license](LICENSE) covers the code and original MHR transfer checkpoints. The [photo and stereo weights](checkpoints/fitting/#training-sources-and-use) have separate research-use conditions. The [example photographs](examples/photos/README.md) are credited under CC BY 2.0. External models retain their own licenses.
