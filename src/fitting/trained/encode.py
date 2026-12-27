"""Adapters for local ViTPose++ and DINOv3-H+ encoders. No automatic model downloads."""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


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
    def extract(self, images, xywh):
        boxes = [[list(map(float, box))] for box in xywh]
        inputs = self.processor(images=images, boxes=boxes, return_tensors="pt").to(self.device)
        expert = torch.zeros(len(images), device=self.device, dtype=torch.long)
        result = self.model(**inputs, dataset_index=expert)
        people = self.processor.post_process_pose_estimation(result, boxes=boxes)
        points = torch.stack(
            [torch.cat([d[0]["keypoints"], d[0]["scores"][:, None]], -1)[5:] for d in people]
        )
        return points.cpu().numpy(), self.embedding.float().cpu().numpy()


class BodyTokens:
    def __init__(self, weights, device, hub=None, *, cpu_float32=False):
        hub = hub or Path(torch.hub.get_dir()) / "facebookresearch_dinov3_main"
        if not (Path(hub) / "hubconf.py").is_file():
            raise FileNotFoundError(f"Expected a local DINOv3 source tree in {hub}")
        state = torch.load(weights, weights_only=True, mmap=True, map_location="cpu")
        sd = {
            k.removeprefix("backbone.encoder."): v
            for k, v in state.items()
            if k.startswith("backbone.encoder.")
        }
        self.encoder = torch.hub.load(str(hub), "dinov3_vith16plus", source="local", pretrained=False)
        self.device = torch.device(device)
        # The body checkpoint omits the mask token since no patches are masked.
        sd.setdefault("mask_token", torch.zeros_like(self.encoder.mask_token, dtype=sd["cls_token"].dtype))
        self.encoder.load_state_dict(sd, strict=True, assign=True)
        self.encoder.eval().to(self.device)
        # Some CPUs emulate bfloat16 and take minutes for a single crop.
        self.cpu_float32 = cpu_float32 and self.device.type == "cpu"
        if self.cpu_float32:
            self.encoder.float()

    @torch.inference_mode()
    def extract(self, images, boxes, points):
        crops, locations = [], []
        for rgb, box, p in zip(images, boxes, points, strict=True):
            x, y, w, h = box
            origin = np.asarray([x + w / 2, y + h / 2])
            extent = max(w, h) * 1.25
            A = np.c_[np.eye(2) * 512 / extent, 256 - origin * 512 / extent]
            crops.append(cv2.warpAffine(rgb, A, (512, 512)))
            locations.append((p[:, :2] - origin) * 2 / extent)
        x = torch.as_tensor(np.stack(crops), device=self.device, dtype=torch.float32) / 255
        x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=not self.cpu_float32):
            z = self.encoder.get_intermediate_layers(
                x.permute(0, 3, 1, 2).to(torch.float32 if self.cpu_float32 else torch.bfloat16),
                n=1,
                reshape=True,
                norm=True,
            )[-1]
        z = z.float()
        grid = x.new_tensor(np.stack(locations))[:, None]
        local = F.grid_sample(z, grid, padding_mode="border", align_corners=False).squeeze(2).transpose(1, 2)
        return torch.cat([local, z.mean((-1, -2))[:, None]], 1).cpu().half().numpy()


class ImageEncoder:
    """Extract the same ViTPose++ vector and thirteen DINOv3 tokens used in training."""

    def __init__(self, vitpose, backbone, *, dinov3_source=None, device="cpu"):
        self.pose = Encoder(vitpose, device)
        self.tokens = BodyTokens(backbone, device, hub=dinov3_source, cpu_float32=True)

    def __call__(self, rgb, box):
        values = self.batch([rgb], [box])
        return {k: v[0] for k, v in values.items()}

    def batch(self, images, boxes):
        boxes = np.asarray(boxes, dtype=np.float32)
        if (
            len(images) == 0
            or boxes.shape != (len(images), 4)
            or not np.isfinite(boxes).all()
            or (boxes[:, 2:] <= 0).any()
        ):
            raise ValueError("Expected one xywh person box per image")
        if any(im.dtype != np.uint8 or im.ndim != 3 or im.shape[-1] != 3 for im in images):
            raise ValueError("Expected RGB uint8 images")
        points, feature = self.pose.extract(images, boxes)
        return dict(
            points=points,
            feature=feature.astype(np.float16),
            box=boxes,
            size=np.array([im.shape[1::-1] for im in images]),
            tokens=self.tokens.extract(images, boxes, points),
        )
