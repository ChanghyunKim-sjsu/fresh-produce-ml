"""Image preprocessing and augmentation."""

import numpy as np
from PIL import Image
from torchvision import transforms

# Channel statistics of ImageNet, used by the pretrained backbones.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PadToSquare:
    """Add borders so a wide or tall photo becomes square without cropping it.

    The fill is the median colour of the photo's edge pixels, so it blends with a
    plain background. Square images pass through unchanged.
    """

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        if width == height:
            return image
        pixels = np.asarray(image.convert("RGB"))
        edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        side = max(width, height)
        square = Image.new("RGB", (side, side), tuple(int(v) for v in np.median(edge, axis=0)))
        square.paste(image, ((side - width) // 2, (side - height) // 2))
        return square


def build_transform(image_size: int, augmentation: str = "none") -> transforms.Compose:
    """Build the pipeline; use ``augmentation="none"`` for validation and test.

    Colour is a freshness cue, so the basic recipe changes saturation only a
    little and never shifts hue.
    """
    if augmentation == "none":
        steps = [PadToSquare(), transforms.Resize((image_size, image_size))]
    elif augmentation == "basic":
        steps = [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
    elif augmentation == "strong":
        steps = [
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
        ]
    else:
        raise ValueError(f"Unknown augmentation: {augmentation!r}")
    return transforms.Compose(
        steps + [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    )
