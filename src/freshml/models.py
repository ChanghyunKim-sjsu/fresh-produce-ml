"""Backbones with two heads: freshness stage and produce type."""

import timm
import torch
from torch import nn

from freshml.data import FRESHNESS, PRODUCE


class SmallCNN(nn.Module):
    """Baseline trained from scratch: five conv blocks and global average pooling."""

    def __init__(self, channels=(32, 64, 128, 256, 256)):
        super().__init__()
        blocks, previous = [], 3
        for width in channels:
            blocks += [
                nn.Conv2d(previous, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            previous = width
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.num_features = previous

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images)


class FreshnessModel(nn.Module):
    """Shared backbone, one linear head per task."""

    def __init__(self, backbone: nn.Module, dropout: float = 0.2):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.freshness_head = nn.Linear(backbone.num_features, len(FRESHNESS))
        self.produce_head = nn.Linear(backbone.num_features, len(PRODUCE))
        self.backbone_frozen = False

    def freeze_backbone(self) -> None:
        """Train the heads only; batch-norm statistics stay fixed too."""
        self.backbone_frozen = True
        self.backbone.requires_grad_(False)

    def train(self, mode: bool = True) -> "FreshnessModel":
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.dropout(self.backbone(images))
        return self.freshness_head(features), self.produce_head(features)


def build_model(name: str, pretrained: bool = False, dropout: float = 0.2) -> FreshnessModel:
    """``small_cnn`` or any timm backbone name."""
    if name == "small_cnn":
        return FreshnessModel(SmallCNN(), dropout)
    backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
    # MobileNetV3 in timm applies a final conv after pooling, so its output is
    # wider than ``num_features``; ``head_hidden_size`` holds the real width.
    backbone.num_features = getattr(backbone, "head_hidden_size", backbone.num_features)
    return FreshnessModel(backbone, dropout)
