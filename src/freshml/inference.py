"""Predict one photo with a model package, with a Grad-CAM explanation.

Usage:
    python -m freshml.inference photo.jpg --model models/v1 --gradcam heat.jpg
"""

import argparse
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from freshml import metrics
from freshml.data import FRESHNESS, PRODUCE
from freshml.evaluate import load_run
from freshml.gradcam import grad_cam, overlay
from freshml.shelf_life import shelf_life
from freshml.transforms import PadToSquare, build_transform

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
MAX_PIXELS = 50_000_000  # above current phone cameras, below memory trouble
MIN_SIDE = 32
WORKING_SIDE = 1024  # large photos are shrunk to this before preprocessing
DISPLAY_SIDE = 448


class BadPhoto(ValueError):
    """The uploaded bytes are not a photo we can use."""


def load_photo(data: bytes) -> Image.Image:
    """Decode, check and orient a photo; returns an RGB image."""
    try:
        image = Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise BadPhoto("The image is too large (more than 50 megapixels).")
        if min(image.size) < MIN_SIDE:
            raise BadPhoto(f"The image is too small (under {MIN_SIDE} pixels on one side).")
        image.load()
        image = ImageOps.exif_transpose(image)  # phones store rotation as a tag
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            # Put see-through areas on white instead of letting them turn black.
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        return image.convert("RGB")
    except BadPhoto:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise BadPhoto("Not a readable JPEG, PNG or WebP image.") from error


class Predictor:
    """One loaded model package."""

    def __init__(self, package_dir: Path, device: str = "cpu"):
        self.card = json.loads((package_dir / "model.json").read_text())
        self.model, config = load_run(package_dir, torch.device(device))
        self.transform = build_transform(config["image_size"])
        # Grad-CAM hooks into the shared model, so one photo at a time.
        self.lock = threading.Lock()

    def predict(self, photo: Image.Image) -> tuple[dict, dict]:
        """Result values, and the images ``input`` (what the model saw) and ``gradcam``."""
        started = time.perf_counter()
        photo = photo.copy()
        photo.thumbnail((WORKING_SIDE, WORKING_SIDE))
        tensor = self.transform(photo)
        device = next(self.model.parameters()).device
        with self.lock:
            with torch.no_grad():
                freshness_logits, produce_logits = self.model(tensor.unsqueeze(0).to(device))
            freshness = metrics.probabilities(
                freshness_logits.cpu().numpy(), self.card["temperature"])[0]
            produce = metrics.probabilities(produce_logits.cpu().numpy())[0]
            cam, _ = grad_cam(self.model, tensor, class_index=int(freshness.argmax()))

        seen = PadToSquare()(photo).resize((DISPLAY_SIDE, DISPLAY_SIDE))
        cam = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (DISPLAY_SIDE, DISPLAY_SIDE), Image.Resampling.BILINEAR)
        images = {"input": seen, "gradcam": overlay(seen, np.asarray(cam) / 255.0)}

        stage, kind = FRESHNESS[int(freshness.argmax())], PRODUCE[int(produce.argmax())]
        confidence = float(freshness.max())
        threshold = self.card["uncertain_threshold"]
        sure = threshold is not None and confidence >= threshold
        record = (self.card.get("track_record") or {}).get("per_produce", {}).get(kind)
        result = {
            "model_version": self.card["version"],
            "status": "ok" if sure else "uncertain",
            "threshold": threshold,
            "freshness": {
                "label": stage,
                "confidence": confidence,
                "probabilities": {name: float(p) for name, p in zip(FRESHNESS, freshness)},
            },
            "produce": {"label": kind, "confidence": float(produce.max())},
            # No shelf life when the stage is not trusted.
            "shelf_life": shelf_life(kind, stage) if sure else None,
            "track_record": record,
            "inference_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        return result, images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photo", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/v1"))
    parser.add_argument("--gradcam", type=Path, help="save the heatmap overlay here")
    args = parser.parse_args()

    result, images = Predictor(args.model).predict(load_photo(args.photo.read_bytes()))
    print(json.dumps(result, indent=2))
    if args.gradcam:
        images["gradcam"].save(args.gradcam)


if __name__ == "__main__":
    main()
