"""Reuse the existing pose detector's crop and intermediate image features."""

from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .photo import Mixer
from .weights import DEFAULT_WEIGHTS, load_weights


class Encoder:
    def __init__(self, weights, device="cpu"):
        from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor

        self.model = (
            VitPoseForPoseEstimation.from_pretrained(weights, local_files_only=True).eval().to(device)
        )
        self.processor = VitPoseImageProcessor.from_pretrained(weights, local_files_only=True)
        self.device = device
        self.model.backbone.register_forward_hook(self._pool)

    def _pool(self, module, inp, out):
        self.embedding = out.feature_maps[-1].mean(1)

    @torch.inference_mode()
    def detect(self, images, xywh):
        boxes = [[list(map(float, box))] for box in xywh]
        inputs = self.processor(images=images, boxes=boxes, return_tensors="pt").to(self.device)
        expert = torch.zeros(len(images), device=self.device, dtype=torch.long)
        result = self.model(**inputs, dataset_index=expert)
        people = self.processor.post_process_pose_estimation(result, boxes=boxes)
        points = torch.stack([torch.cat([d[0]["keypoints"], d[0]["scores"][:, None]], -1) for d in people])
        return points, inputs["pixel_values"]

    @torch.inference_mode()
    def extract(self, images, xywh):
        points, _ = self.detect(images, xywh)
        return points[:, 5:].cpu().numpy(), self.embedding.float().cpu().numpy()


def pose_grid(landmarks, boxes):
    """Map original pixels to the padded 192 by 256 ViTPose input, in grid_sample coordinates."""
    center = boxes[:, :2] + boxes[:, 2:] * 0.5
    height = torch.maximum(boxes[:, 3], boxes[:, 2] / 0.75) * 1.25
    extent = height[:, None] * boxes.new_tensor([0.75, 1.0])
    grid = (landmarks[..., :2] - center[:, None]) * 2 / extent[:, None]
    return torch.cat([grid, landmarks[..., 2:]], -1)


def sample_joints(image, grid):
    """One feature per body joint, plus the average over the crop."""
    picked = F.grid_sample(image, grid[:, None], padding_mode="border", align_corners=False)
    return torch.cat([picked.squeeze(2).transpose(1, 2), image.mean((-2, -1))[:, None]], 1)


class PoseCrops(Encoder):
    """Run ViTPose++ once. Capture spatial cues while the detector measures the joints."""

    def __init__(self, weights, device="cpu"):
        super().__init__(weights, device)
        self.stages = {}
        blocks = self.model.backbone.encoder.layer
        if len(blocks) != 24:
            raise ValueError("Expected the 24-block ViTPose++ Large backbone")
        for stage in (12, 18, 24):
            blocks[stage - 1].register_forward_hook(partial(self._capture, stage))

    def _capture(self, stage, module, args, output):
        self.stages[stage] = output

    @torch.inference_mode()
    def observe(self, images, boxes):
        try:
            points, image = self.detect(images, boxes)
            points = points.to(device=image.device, dtype=torch.float32)
            pose = pose_grid(points, image.new_tensor(boxes))
            stages = []
            for k in (12, 18, 24):
                f = self.stages[k]
                if f.shape[1:] != (192, 1024):
                    raise ValueError("Expected ViTPose++ Large with 192 x 256 crops")
                f = F.layer_norm(f.float(), (1024,))
                stages.append(
                    sample_joints(f.transpose(1, 2).reshape(len(f), 1024, 16, 12), pose[:, 5:, :2])
                )
            cues = {"rgb": F.avg_pool2d(image, 2), "pose": pose, "spatial": torch.cat(stages, -1)}
            data = {
                "points": points[:, 5:].cpu().numpy(),
                "feature": self.embedding.half().cpu().numpy(),
                "size": np.asarray([im.shape[1::-1] for im in images]),
                "box": boxes,
            }
            return data, cues
        finally:
            self.stages.clear()


class CropEncoder(nn.Module):
    """Turn a person crop and the detector's spatial cues into 12 joint tokens and one image token."""

    def __init__(self):
        super().__init__()

        channels = 192
        for name, width in (("spatial", 3072), ("token", 1280)):
            self.register_buffer(name + "_mean", torch.zeros(13, width))
            self.register_buffer(name + "_std", torch.ones(13, width))

        self.rgb = nn.Sequential(
            nn.Conv2d(3, 32, 4, 4, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 1, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 96, 3, 1, 1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Conv2d(96, 96, 3, 1, 1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
        )
        self.image = nn.Sequential(nn.Dropout(0.18), nn.Linear(96, channels))
        self.local = nn.Sequential(nn.Dropout(0.32), nn.Linear(3072, channels))
        self.pose = nn.Sequential(nn.Linear(54, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.slot = nn.Parameter(torch.randn(1, 13, channels) * 0.25)
        self.blocks = nn.Sequential(Mixer(channels, 0.12), Mixer(channels, 0.12))
        self.readout = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 1280))

    @classmethod
    def from_weights(cls, weights=DEFAULT_WEIGHTS, device="cpu"):
        model = cls()
        model.load_state_dict(load_weights(weights, "photo/encoder.safetensors"), strict=True)
        return model.eval().to(device)

    def forward(self, rgb, pose, spatial):
        grid = pose[:, 5:, :2]
        image = sample_joints(self.rgb(rgb).float(), grid)
        # Anchor each joint to the whole pose and the five face landmarks.
        xy = torch.cat([grid, grid[:, 6:8].mean(1, keepdim=True)], 1)
        rel = pose[:, None, :, :2] - xy[:, :, None]
        # Attenuate offsets from uncertain face and body measurements.
        conf = pose[:, None, :, 2:] + 0.3
        geom = torch.cat(
            [xy, xy.norm(dim=-1, keepdim=True), (rel * conf * 2).flatten(2), rel.norm(dim=-1)], -1
        )
        local = ((spatial - self.spatial_mean) / self.spatial_std).clamp(-4, 4)
        x = self.slot + self.local(local) + 0.45 * self.image(image) + 0.7 * self.pose(geom.clamp(-4, 4))
        y = self.readout(self.blocks(x)).float()
        return y * self.token_std + self.token_mean
