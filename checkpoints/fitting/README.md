# Trained GNM fitting weights

A normal clone includes all 16 SafeTensors files (61.82 MiB). The [inference module](../../src/fitting/trained) reads them locally and checks each file against [SHA256SUMS](SHA256SUMS) before deserializing it. There are no optimizer states, training examples, comparison models or third-party encoder weights in this directory.

For a CPU check from the repository root, run the following commands.

```bash
python -m pip install -r requirements.txt
python -m examples.check_weights
```

This runs the crop encoder, ensembles, calibration and all nine REHAB and five MADS evaluation folds with synthetic joints, a blank crop and zero detector features. It checks the files and model interfaces. To fit real images, follow the [photo and stereo examples](../../examples/README.md#trained-photo-fitting).

## Choosing a checkpoint

| Path | Used for |
| --- | --- |
| [photo/encoder.safetensors](photo/encoder.safetensors) | GNM crop encoder, 6.86 MiB. Combines RGB, 17 landmarks and spatial features from three ViTPose++ Large layers. Produces 12 joint tokens and one global token. |
| [photo/pose.safetensors](photo/pose.safetensors) | Three direct GNM pose predictors. Their averaged predictions initialize the 64 joint orientations. |
| [photo/depth.safetensors](photo/depth.safetensors) | Three V3 depth heads operating on joint geometry and image features. |
| [photo/body.safetensors](photo/body.safetensors) | Three V3 networks predicting hip-relative XYZ for 12 joints and 169 native identity coefficients. Their depth is averaged with the depth heads. |
| [stereo/markers.safetensors](stereo/markers.safetensors) | Default V7 motion filter, three temporal regressors and anatomical offsets fitted with all training participants. |
| [stereo/calibration.safetensors](stereo/calibration.safetensors) | MADS two-camera room corrections and V9 optical landmark calibration for the two supported marker layouts. |
| [stereo/paired.safetensors](stereo/paired.safetensors) | Paired RGB calibration for MADS layouts 15 and 19. Includes the full fit and five participant-excluded fits. |
| [stereo/evaluation/](stereo/evaluation/) | Nine alternative V7 models. Each excludes one REHAB24-6 participant from marker training. Use only the matching fold for leave-one-person-out evaluation. |

`ImageEncoder` loads the crop encoder when fitting RGB. `TrainedFitter` loads the pose, depth and body ensembles. The default stereo path adds the calibration file and **one** motion file. The paired path loads only the paired calibration on top of the image models. V10 fits the feet, head and expressions by optimization and uses separately supplied head assets. There is no additional V10 neural checkpoint.

```python
from src.fitting.trained import TrainedFitter

fitter = TrainedFitter("assets/gnm_body_v4_static.npz")
# Exclude participant 3 from the motion filter only
held_out = TrainedFitter("assets/gnm_body_v4_static.npz", exclude=3)
```

The packaged crop encoder includes all nine motion training participants. For a participant-excluded test, supply features from a matching separately trained encoder fold or the original frozen reference encoder. Selecting `exclude` alone only changes the stereo filter.

For a custom on-disk location, pass the directory containing `SHA256SUMS` as `weights=...` and retain the directory structure. The three photo ensembles use model indices 0 through 2. The motion files contain only the GNM branch. The original [MHR transfer weights](../) remain separate.

## Training sources and use

The repository's MIT grant for the code and original transfer checkpoints does not extend to this research bundle. The stereo motion models and the new crop encoder use REHAB24-6 data. See the **noncommercial academic or nonprofit research** guidance in the [REHAB24-6 terms](https://zenodo.org/records/13305826). The record lists the contact for other uses and the requested citation. Consult the licenses of the external assets used in your application.

- The photo networks used transferred [COCO](https://cocodataset.org/) training poses. Additional depth supervision used synthetic projections and synchronized generated views. [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE) and [MHR](https://github.com/facebookresearch/MHR) supplied teacher information. The original feature targets came from [ViTPose++ Large](https://huggingface.co/usyd-community/vitpose-plus-large) and the [DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) backbone in [SAM 3D Body DINOv3](https://huggingface.co/facebook/sam-3d-body-dinov3).
- We trained the GNM crop encoder on cached teacher features and 3D targets from 1,600 COCO training images and 726 generated views. We fine-tuned it on optical motion capture from 1,104 camera images across 23 REHAB24-6 recordings. The encoder runs without SAM at inference. The training pipeline used SAM-derived targets.
- The marker networks learned from synchronized image observations and motion capture. [REHAB24-6](https://zenodo.org/records/13305826) by Andrej Černek, Jan Sedmidubsky, Petra Budikova, Miriama Jánošová, Lukáš Katzer and Michal Procházka is listed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Cite A. Černek, J. Sedmidubsky and P. Budikova, *REHAB24-6: Physical Therapy Dataset for Analyzing Pose Estimation Methods*, SISAP 2024.
- [MADS](https://visal.cs.cityu.edu.hk/research/mads/) by Weichen Zhang, Zhiguang Liu, Liuyang Zhou, Howard Leung and Antoni B. Chan provided optical targets for marker training and camera calibration. See the [original notice](stereo/MADS-NOTICE.txt).
- Motion filtering used tracks from the [CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu/), supported by NSF grant 0196217, via the [BVH conversion by Bruce Hahne](https://github.com/una-dinosauria/cmu-mocap/tree/09a07f54f3bbb58797325f009282d0b2048a2871).

We trained the optional paired calibration on 720 synchronized frame pairs from the MADS development windows. It uses RGB-derived body and foot observations, predicted camera poses and camera calibration. The regression shares coefficients between left and right limbs. It fits both world and hip-relative errors with robust reweighting. Use `TrainedFitter(paired=True, exclude=100)` through `exclude=104` only to evaluate the corresponding MADS participants. The default `paired=True` model includes all five people.

## Limits

The photo model estimates relative depth. Stereo needs synchronized views, known camera geometry, a level floor and consistent person selection. The layouts reflect the training data and may bias results in other setups. Occlusions, loose clothing, a poor foreground mask and extreme poses can still produce plausible-looking but inaccurate meshes. See the [evaluation notes](../../examples/README.md#evaluation-notes).
