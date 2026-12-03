"""Grad-CAM, written from the method of Selvaraju et al. (2017).

The heatmap shows which image regions raised the score of the chosen freshness
stage: gradients of that score are averaged per channel of the last convolutional
feature map, used to weight the channels, summed, and clipped at zero.
"""

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from torch.nn import functional

from freshml.models import FreshnessModel, SmallCNN


def target_layer(model: FreshnessModel) -> torch.nn.Module:
    """Last layer that still has a spatial feature map."""
    backbone = model.backbone
    if isinstance(backbone, SmallCNN):
        return backbone.features[-3]  # last max-pool, before global pooling
    return backbone.blocks[-1]  # timm MobileNetV3 and EfficientNet


def grad_cam(model: FreshnessModel, image: torch.Tensor, class_index: int | None = None):
    """Heatmap in [0, 1] at input resolution, plus the class it explains.

    ``image`` is one preprocessed tensor of shape (3, H, W).
    """
    model.eval()
    device = next(model.parameters()).device
    captured = {}

    def keep(_module, _inputs, output):
        captured["maps"] = output

    handle = target_layer(model).register_forward_hook(keep)
    try:
        with torch.enable_grad():
            batch = image.unsqueeze(0).to(device).requires_grad_(True)
            logits, _ = model(batch)
            if class_index is None:
                class_index = int(logits.argmax(dim=1))
            gradients, = torch.autograd.grad(logits[0, class_index], captured["maps"])
    finally:
        handle.remove()

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = functional.relu((weights * captured["maps"]).sum(dim=1, keepdim=True))
    cam = functional.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    peak = cam.max()
    return (cam / peak if peak > 0 else cam), class_index


def overlay(photo: Image.Image, cam: np.ndarray, strength: float = 0.5) -> Image.Image:
    """Blend the heatmap over the photo; weak regions stay close to the original."""
    photo = photo.convert("RGB").resize((cam.shape[1], cam.shape[0]))
    colour = colormaps["turbo"](cam)[..., :3]
    base = np.asarray(photo, dtype=float) / 255.0
    alpha = strength * cam[..., None]
    mixed = (1 - alpha) * base + alpha * colour
    return Image.fromarray((mixed * 255).round().astype(np.uint8))
