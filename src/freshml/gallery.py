"""Grad-CAM gallery of correct predictions and failures.

Examples are picked by rule, not by hand: for each (true, predicted) pair of
freshness stages, the most confident cases.

Usage:
    python -m freshml.gallery runs/mobilenetv3 --split test
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from freshml.data import FRESHNESS
from freshml.evaluate import load_run
from freshml.gradcam import grad_cam, overlay
from freshml.transforms import build_transform

NAMES = {"fresh": "Fresh", "semi_fresh": "Semi-fresh", "rotten": "Rotten"}
CORRECT = [(stage, stage) for stage in FRESHNESS]
FAILURES = [
    ("semi_fresh", "fresh"), ("semi_fresh", "rotten"), ("fresh", "semi_fresh"),
    ("rotten", "semi_fresh"), ("fresh", "rotten"), ("rotten", "fresh"),
]
CREDIT = "Photos: AgriFreshNET (Risdin et al., 2026), CC BY 4.0, doi:10.17632/42m5tb7yv9.1"


def pick(predictions: pd.DataFrame, truth: str, predicted: str, count: int) -> pd.DataFrame:
    """Most confident cases of one kind, at most one per capture session."""
    rows = predictions[
        (predictions.freshness == truth) & (predictions.predicted_freshness == predicted)
    ].sort_values(["confidence", "path"], ascending=[False, True])
    return rows.drop_duplicates("group").head(count)


def draw(model, config, predictions, pairs, columns: int, title: str, output: Path) -> None:
    # A kind of mistake that never happened gets no empty row.
    pairs = [pair for pair in pairs if not pick(predictions, *pair, 1).empty]
    transform = build_transform(config["image_size"])
    root = Path(config["image_root"])
    figure, axes = plt.subplots(len(pairs), columns * 2, squeeze=False,
                                figsize=(columns * 4.4, len(pairs) * 2.55))
    for row_axes, (truth, predicted) in zip(axes, pairs):
        for axis in row_axes:
            axis.axis("off")
        for column, row in enumerate(pick(predictions, truth, predicted, columns).itertuples()):
            with Image.open(root / row.path) as image:
                photo = image.convert("RGB")
            cam, _ = grad_cam(model, transform(photo), FRESHNESS.index(predicted))
            left, right = row_axes[2 * column], row_axes[2 * column + 1]
            left.imshow(photo.resize((config["image_size"],) * 2))
            right.imshow(overlay(photo, cam))
            left.set_title(f"{row.produce}: true {NAMES[truth]}", fontsize=9)
            right.set_title(f"said {NAMES[predicted]} ({row.confidence:.2f})", fontsize=9)
    figure.suptitle(title)
    figure.text(0.01, 0.005, CREDIT + ". Heatmap: Grad-CAM for the predicted stage.", fontsize=8,
                color="#555555")
    figure.tight_layout(rect=(0, 0.015, 1, 0.98))
    figure.savefig(output, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()

    model, config = load_run(args.run)
    predictions = pd.read_csv(args.reports / "predictions" / f"{args.split}.csv")
    figures = args.reports / "figures"
    draw(model, config, predictions, CORRECT, 3,
         f"Correct predictions, {args.split} split (most confident)",
         figures / "gradcam_correct.png")
    draw(model, config, predictions, FAILURES, 3,
         f"Failures, {args.split} split (most confident mistakes of each kind)",
         figures / "gradcam_failures.png")
    print("wrote gradcam_correct.png and gradcam_failures.png")


if __name__ == "__main__":
    main()
