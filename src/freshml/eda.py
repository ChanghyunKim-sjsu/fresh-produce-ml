"""Data Understanding: summary numbers and figures from the manifest.

Usage:
    python -m freshml.eda data/processed/manifest.csv reports
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGES = ["fresh", "semi_fresh", "rotten"]
STAGE_LABELS = {"fresh": "Fresh", "semi_fresh": "Semi-fresh", "rotten": "Rotten"}
# Blue and orange, checked for colour-blind separation and contrast on white.
COLOR_ORIGINAL, COLOR_AUGMENTED = "#2a78d6", "#eb6834"
CAMERA_NAME = r"^IMG_(\d{8}_\d{6})"


def capture_times(sources: pd.Series) -> pd.Series:
    """Capture time read from camera file names; NaT when the name has none."""
    stamp = sources.str.extract(CAMERA_NAME)[0]
    return pd.to_datetime(stamp, format="%Y%m%d_%H%M%S", errors="coerce")


def random_split_leakage(manifest: pd.DataFrame, seed: int = 42) -> float:
    """Share of test files whose source photo is also in train (70/15/15 by file)."""
    draw = np.random.default_rng(seed).random(len(manifest))
    keys = list(zip(manifest["produce"], manifest["freshness"], manifest["source"]))
    train = {key for key, value in zip(keys, draw) if value < 0.70}
    test = [key for key, value in zip(keys, draw) if value >= 0.85]
    return float(np.mean([key in train for key in test]))


def summarise(manifest: pd.DataFrame) -> dict:
    """Collect the facts that shape data preparation and modeling."""
    originals = manifest[~manifest["is_augmented"]]
    classes = manifest.groupby(["produce", "freshness"])
    per_class = originals.groupby(["produce", "freshness"]).size()
    labels_per_hash = manifest.groupby("md5")["freshness"].nunique()

    times = originals.assign(time=capture_times(originals["source"]))
    times = times.dropna(subset=["time"]).sort_values(["produce", "freshness", "time"])
    gaps = times.groupby(["produce", "freshness"])["time"].diff().dt.total_seconds()

    return {
        "files": len(manifest),
        "originals": len(originals),
        "augmented": int(manifest["is_augmented"].sum()),
        "classes": classes.ngroups,
        "produce_types": sorted(manifest["produce"].unique()),
        "originals_per_stage": originals["freshness"].value_counts().to_dict(),
        "originals_per_class_min": int(per_class.min()),
        "originals_per_class_max": int(per_class.max()),
        "image_sizes": sorted({f"{w}x{h}" for w, h in zip(manifest.width, manifest.height)}),
        "day_range_fixed_per_class": bool(
            (classes[["day_min", "day_max"]].nunique() == 1).all().all()
        ),
        "random_split_leakage": round(random_split_leakage(manifest), 4),
        "identical_images_with_conflicting_labels": int((labels_per_hash > 1).sum()),
        "originals_with_capture_time": len(times),
        "median_seconds_between_shots": float(gaps.median()),
        "sessions_at_60s_gap": int((gaps.isna() | (gaps > 60)).sum()),
    }


def plot_class_composition(manifest: pd.DataFrame, output: Path) -> None:
    """Original vs augmented file counts for every produce and freshness class."""
    counts = (
        manifest.groupby(["produce", "freshness", "is_augmented"])
        .size()
        .unstack(fill_value=0)
    )
    produce = sorted(manifest["produce"].unique())
    figure, axes = plt.subplots(1, len(STAGES), figsize=(12, 4.5), sharex=True, sharey=True)
    positions = np.arange(len(produce))
    for axis, stage in zip(axes, STAGES):
        stage_counts = counts.xs(stage, level="freshness").reindex(produce)
        original, augmented = stage_counts[False], stage_counts[True]
        style = {"height": 0.65, "edgecolor": "white", "linewidth": 1}
        axis.barh(positions, original, color=COLOR_ORIGINAL, label="Original photos", **style)
        axis.barh(
            positions, augmented, left=original, color=COLOR_AUGMENTED,
            label="Augmented copies", **style,
        )
        for position, value in zip(positions, original):
            axis.text(6, position, str(value), va="center", color="white", fontsize=8)
        axis.set_title(STAGE_LABELS[stage])
        axis.set_xlabel("Files")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(positions, [name.title() for name in produce])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=2, frameon=False)
    figure.suptitle("Every class has 590 files, but the number of real photos varies widely")
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("reports", type=Path, help="folder for the summary and figures")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    figures = args.reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = summarise(manifest)
    (args.reports / "eda_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot_class_composition(manifest, figures / "class_composition.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
