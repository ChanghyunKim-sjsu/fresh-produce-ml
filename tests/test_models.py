import pytest
import torch
from PIL import Image

from freshml.models import build_model
from freshml.transforms import PadToSquare, build_transform


@pytest.mark.parametrize("name", ["small_cnn", "mobilenetv3_large_100", "efficientnet_b0"])
def test_model_has_two_heads_with_the_right_shapes(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        freshness, produce = model(torch.zeros(2, 3, 160, 160))
    assert freshness.shape == (2, 3)
    assert produce.shape == (2, 8)


@pytest.mark.parametrize("augmentation", ["none", "basic", "strong"])
def test_transform_returns_a_square_tensor(augmentation):
    transform = build_transform(160, augmentation)
    assert transform(Image.new("RGB", (512, 512))).shape == (3, 160, 160)


def test_frozen_backbone_stays_fixed_in_training_mode():
    model = build_model("small_cnn")
    model.freeze_backbone()
    model.train()
    assert not model.backbone.training and model.freshness_head.training
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.freshness_head.parameters())


def test_pad_to_square_keeps_the_whole_photo():
    wide = Image.new("RGB", (1280, 720), (200, 200, 200))
    wide.paste((255, 0, 0), (0, 300, 40, 340))  # mark at the left edge
    square = PadToSquare()(wide)
    assert square.size == (1280, 1280)
    assert square.getpixel((10, 600)) == (255, 0, 0)
    assert square.getpixel((640, 10)) == (200, 200, 200)
    assert PadToSquare()(square) is square
