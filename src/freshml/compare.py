"""Collect finished runs into reports/ and compare them (validation split).

Usage:
    python -m freshml.compare baseline mobilenetv3 efficientnet_b0
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml

from freshml.data import FRESHNESS
from freshml.models import build_model

# Checked for colour-blind separation; aqua is light on white, so every bar is
# also labelled with its value and the numbers are written to a table.
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
NAMES = {
    "small_cnn": "Small CNN (scratch)",
    "mobilenetv3_large_100": "MobileNetV3-Large",
    "efficientnet_b0": "EfficientNet-B0",
}
STAGE_LABELS = ("Fresh", "Semi-fresh", "Rotten")


def recalls(confusion: list) -> list:
    matrix = np.array(confusion)
    return (matrix.diagonal() / matrix.sum(axis=1)).tolist()


def collect_run(run: str, runs_dir: Path, reports: Path) -> dict:
    """Copy a run's records into reports/ and summarise its best epoch."""
    source, target = runs_dir / run, reports / "metrics" / run
    target.mkdir(parents=True, exist_ok=True)
    for name in ("config.yaml", "history.json", "val_metrics.json"):
        shutil.copy(source / name, target / name)

    config = yaml.safe_load((source / "config.yaml").read_text())
    best = json.loads((source / "val_metrics.json").read_text())
    history = json.loads((source / "history.json").read_text())
    model = build_model(config["model"])
    parameters = sum(p.numel() for p in model.parameters())

    return {
        "run": run,
        "name": NAMES.get(config["model"], config["model"]),
        "pretrained": config["pretrained"],
        "batch_size": config["batch_size"],
        "parameters_millions": round(parameters / 1e6, 2),
        "best_epoch": best["epoch"],
        "epochs_run": len(history),
        "freshness_macro_f1": best["freshness_macro_f1"],
        "freshness_accuracy": best["freshness_accuracy"],
        "recall": dict(zip(FRESHNESS, recalls(best["freshness_confusion"]))),
        "produce_macro_f1": best["produce_macro_f1"],
        "shelf_life_accuracy": best["shelf_life_accuracy"],
        "minutes": round(sum(row["seconds"] for row in history) / 60, 1),
        "val_f1_by_epoch": [row["val_freshness_macro_f1"] for row in history],
    }


def markdown_table(rows: list) -> str:
    header = (
        "| Model | Params (M) | Freshness macro-F1 | Accuracy | Recall fresh / semi / rotten "
        "| Produce macro-F1 | Shelf-life lookup | Best epoch |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for row in rows:
        stage = " / ".join(f"{row['recall'][name]:.3f}" for name in FRESHNESS)
        lines.append(
            f"| {row['name']} | {row['parameters_millions']} | {row['freshness_macro_f1']:.3f} "
            f"| {row['freshness_accuracy']:.3f} | {stage} | {row['produce_macro_f1']:.3f} "
            f"| {row['shelf_life_accuracy']:.3f} | {row['best_epoch']} of {row['epochs_run']} |"
        )
    return header + "\n".join(lines) + "\n"


def plot_comparison(rows: list, output: Path) -> None:
    """Left: scores per model. Right: validation F1 over the epochs."""
    figure, (bars, curves) = plt.subplots(
        1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    groups = ("Macro-F1",) + tuple(f"Recall\n{label}" for label in STAGE_LABELS)
    positions = np.arange(len(groups))
    width = 0.8 / len(rows)
    for index, (row, color) in enumerate(zip(rows, COLORS)):
        values = [row["freshness_macro_f1"]] + [row["recall"][name] for name in FRESHNESS]
        offsets = positions + (index - (len(rows) - 1) / 2) * width
        drawn = bars.bar(offsets, values, width, color=color, edgecolor="white",
                         linewidth=1.5, label=row["name"])
        bars.bar_label(drawn, fmt="%.2f", fontsize=8, padding=2)
        epochs = np.arange(1, len(row["val_f1_by_epoch"]) + 1)
        curves.plot(epochs, row["val_f1_by_epoch"], color=color, linewidth=2)
        best = row["best_epoch"]
        curves.plot(best, row["val_f1_by_epoch"][best - 1], "o", color=color,
                    markersize=8, markeredgecolor="white")

    bars.set_xticks(positions, groups)
    bars.set_ylim(0, 1)
    bars.set_title("Freshness scores at each model's best epoch")
    curves.set_title("Validation macro-F1 by epoch (dot = best)")
    curves.set_xlabel("Epoch")
    curves.set_ylim(0, 1)
    for axis in (bars, curves):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axis.set_axisbelow(True)
    handles, labels = bars.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=len(rows), frameon=False)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help=f"up to {len(COLORS)} folder names under runs/")
    parser.add_argument("--name", default="backbones", help="name of the comparison")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if len(args.runs) > len(COLORS):
        parser.error(f"compare at most {len(COLORS)} runs at a time")

    rows = [collect_run(run, args.runs_dir, args.reports) for run in args.runs]
    (args.reports / "figures").mkdir(parents=True, exist_ok=True)
    summary = args.reports / "metrics" / f"{args.name}.json"
    summary.write_text(json.dumps(rows, indent=2) + "\n")
    (args.reports / "metrics" / f"{args.name}.md").write_text(markdown_table(rows))
    plot_comparison(rows, args.reports / "figures" / f"{args.name}.png")
    print(markdown_table(rows))


if __name__ == "__main__":
    main()
