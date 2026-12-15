from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34


class Fusion(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 256, 1, bias=False),
            nn.GroupNorm(16, 256),
            nn.GELU(),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.GroupNorm(16, 256),
            nn.GELU(),
        )

    def forward(self, value):
        return self.net(value)


class SpatialMaskedAverage(nn.Module):
    """Pool a 40x40 feature map into sixteen masked 10x10 regions."""

    def forward(self, features, valid):
        batch, channels, height, width = features.shape
        if (height, width) != (40, 40):
            raise RuntimeError("Expected a 40x40 fused feature map")
        regions = (
            features.reshape(batch, channels, 4, 10, 4, 10)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch, 16, channels, 100)
        )
        mask = (
            valid.reshape(batch, 1, 4, 10, 4, 10)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch, 16, 1, 100)
        )
        pooled = (regions * mask).sum(-1) / mask.sum(-1).clamp_min(1)
        return pooled.reshape(batch, 16 * channels)


class DualJawEncoder(nn.Module):
    """Fixed ResNet34 dual-jaw convolutional encoder from the selected run."""

    output_dim = 4128

    def __init__(self):
        super().__init__()
        base = resnet34(weights=None)

        def stem():
            return nn.Sequential(
                nn.Conv2d(2, 64, 7, stride=2, padding=3, bias=False),
                copy.deepcopy(base.bn1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )

        self.upper_stem = stem()
        self.lower_stem = stem()
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.proj16 = nn.Conv2d(256, 256, 1)
        self.proj32 = nn.Conv2d(512, 256, 1)
        self.xy_mlp = nn.Sequential(
            nn.Linear(2, 64),
            nn.GELU(),
            nn.Linear(64, 256),
        )
        self.fuse16 = Fusion(512)
        self.fuse32 = Fusion(512)
        self.fuse_scales = Fusion(512)
        self.pool = SpatialMaskedAverage()

    @staticmethod
    def _position(xy, size, mlp, dtype):
        coordinates = F.interpolate(
            xy, size=(size, size), mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1)
        return mlp(coordinates.to(dtype)).permute(0, 3, 1, 2)

    def _encode(self, image):
        upper_input = torch.stack((image[:, 0], image[:, 2]), dim=1)
        lower_input = torch.stack((image[:, 1], image[:, 3]), dim=1)
        upper = self.upper_stem(upper_input)
        lower = self.lower_stem(lower_input)
        combined = torch.cat((upper, lower), dim=0)
        combined = self.layer1(combined)
        combined = self.layer2(combined)
        stride16 = self.layer3(combined)
        stride32 = self.layer4(stride16)
        return tuple(value.chunk(2, dim=0) for value in (stride16, stride32))

    def forward(self, batch):
        image = batch["image"]
        xy = batch["xy"]
        upper_mask = batch["upper_mask"]
        lower_mask = batch["lower_mask"]

        (upper16, lower16), (upper32, lower32) = self._encode(image)
        upper16 = self.proj16(upper16)
        lower16 = self.proj16(lower16)
        upper32 = self.proj32(upper32)
        lower32 = self.proj32(lower32)

        position16 = self._position(xy, 40, self.xy_mlp, upper16.dtype)
        position32 = self._position(xy, 20, self.xy_mlp, upper32.dtype)
        upper16 = upper16 + position16
        lower16 = lower16 + position16
        upper32 = upper32 + position32
        lower32 = lower32 + position32

        upper_valid16 = F.adaptive_max_pool2d(upper_mask.float(), (40, 40)).bool()
        lower_valid16 = F.adaptive_max_pool2d(lower_mask.float(), (40, 40)).bool()
        upper_valid32 = F.adaptive_max_pool2d(upper_mask.float(), (20, 20)).bool()
        lower_valid32 = F.adaptive_max_pool2d(lower_mask.float(), (20, 20)).bool()

        valid16 = upper_valid16 | lower_valid16
        valid32 = upper_valid32 | lower_valid32
        fine = self.fuse16(torch.cat((upper16, lower16), dim=1)) * valid16
        coarse = self.fuse32(torch.cat((upper32, lower32), dim=1)) * valid32
        coarse = F.interpolate(
            coarse, size=(40, 40), mode="bilinear", align_corners=False
        )
        fused = self.fuse_scales(torch.cat((fine, coarse), dim=1)) * valid16

        spatial = self.pool(fused, valid16)
        occupancy = torch.cat(
            (
                F.adaptive_avg_pool2d(upper_mask.float(), (4, 4)).flatten(1),
                F.adaptive_avg_pool2d(lower_mask.float(), (4, 4)).flatten(1),
            ),
            dim=1,
        )
        return torch.cat((spatial, occupancy), dim=1)


def _head(output_dim: int):
    return nn.Sequential(
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(256, output_dim),
    )


def normalize_output(raw_rotation, raw_translation, translation_scale):
    quaternion = raw_rotation.float()
    translation = raw_translation.float() * translation_scale
    if not torch.isfinite(quaternion).all() or not torch.isfinite(translation).all():
        raise RuntimeError("Model produced a non-finite transform")
    norm = torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    degenerate = norm.squeeze(-1) < 1e-8
    identity = torch.zeros_like(quaternion)
    identity[..., 0] = 1
    quaternion = torch.where(
        degenerate[..., None], identity, quaternion / norm.clamp_min(1e-8)
    )
    quaternion = torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)
    return quaternion, translation, degenerate


class ArticulationModel(nn.Module):
    """Fixed production architecture with state-dict names matching training."""

    def __init__(self, translation_scale_mm=10.0):
        super().__init__()
        self.translation_scale_mm = translation_scale_mm
        self.encoder = DualJawEncoder()
        self.shared = nn.Sequential(
            nn.Linear(self.encoder.output_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.rotation_head = _head(4)
        self.translation_head = _head(3)

    def forward(self, batch):
        shared = self.shared(self.encoder(batch))
        return normalize_output(
            self.rotation_head(shared),
            self.translation_head(shared),
            self.translation_scale_mm,
        )
