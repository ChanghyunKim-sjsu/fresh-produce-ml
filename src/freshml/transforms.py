"""Image preprocessing and augmentation."""

from torchvision import transforms

# Channel statistics of ImageNet, used by the pretrained backbones.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(image_size: int, augmentation: str = "none") -> transforms.Compose:
    """Build the pipeline; use ``augmentation="none"`` for validation and test.

    Colour is a freshness cue, so the basic recipe changes saturation only a
    little and never shifts hue.
    """
    if augmentation == "none":
        steps = [transforms.Resize((image_size, image_size))]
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
