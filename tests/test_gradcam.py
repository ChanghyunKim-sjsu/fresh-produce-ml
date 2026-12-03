import pytest
import torch
from PIL import Image

from freshml.gradcam import grad_cam, overlay
from freshml.models import build_model


@pytest.mark.parametrize("name", ["small_cnn", "mobilenetv3_large_100", "efficientnet_b0"])
def test_grad_cam_returns_a_normalised_map(name):
    torch.manual_seed(0)
    model = build_model(name)
    cam, class_index = grad_cam(model, torch.randn(3, 160, 160), class_index=1)
    assert cam.shape == (160, 160) and class_index == 1
    assert cam.min() >= 0 and cam.max() <= 1
    assert overlay(Image.new("RGB", (512, 512)), cam).size == (160, 160)
