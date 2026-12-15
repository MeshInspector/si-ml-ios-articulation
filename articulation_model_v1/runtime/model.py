import torch
from torch import nn
from torchvision.models import resnet34


def normalize_output(raw_rotation, raw_translation, translation_scale):
    q, t = raw_rotation.float(), raw_translation.float() * translation_scale
    if not torch.isfinite(q).all() or not torch.isfinite(t).all():
        raise RuntimeError("Model produced a non-finite transform")
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    if not torch.isfinite(norm).all():
        raise RuntimeError("Model produced an unnormalizable rotation")
    degenerate = norm.squeeze(-1) < 1e-8
    identity = torch.zeros_like(q)
    identity[..., 0] = 1
    q = torch.where(degenerate[..., None], identity, q / norm.clamp_min(1e-8))
    # Predictor also normalizes a second time when serializing its result.
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)
    q = torch.where(q[..., :1] < 0, -q, q)
    return q, t, degenerate


class ArticulationModel(nn.Module):
    """Fixed deployed architecture; state_dict names match the trained model."""

    def __init__(self, translation_scale_mm=10.0):
        super().__init__()
        self.translation_scale_mm = translation_scale_mm
        self.backbone = resnet34(weights=None)
        self.backbone.conv1 = nn.Conv2d(4, 64, 7, stride=2, padding=3, bias=False)
        self.backbone.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.backbone.fc = nn.Identity()
        self.shared = nn.Sequential(nn.Linear(8192, 512), nn.ReLU(), nn.Dropout(0.1))
        self.rotation_head = self._head(4)
        self.translation_head = self._head(3)

    @staticmethod
    def _head(output):
        return nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, output))

    def forward(self, image):
        x = self.shared(self.backbone(image))
        return normalize_output(self.rotation_head(x), self.translation_head(x), self.translation_scale_mm)

