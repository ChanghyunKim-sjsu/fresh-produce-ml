"""Table and chart for the one-factor-at-a-time ablations (validation split).

Usage:
    python -m freshml.ablations
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from freshml.compare import collect_run

REFERENCE = "mobilenetv3"
LEAKY = "abl_random_split"
LABELS = {
    REFERENCE: "Reference (pretrained, basic aug, 224 px)",
    "abl_aug_none": "No augmentation",
    "abl_aug_strong": "Strong augmentation (RandAugment)",
    "abl_size160": "160 px input",
    "abl_single_task": "Single task (freshness only)",
    "abl_label_smoothing": "Label smoothing 0.1",
    "abl_frozen": "Frozen backbone *",
    "abl_scratch": "No pretraining *",
    LEAKY: "Random file split (leaky)",
}
# Blue and orange were checked for colour-blind separation; grey marks the
# reference. Each bar also carries its name and value.
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#7a7a7a"


def markdown_table(rows: list) -> str:
    reference = next(r for r in rows if r["run"] == REFERENCE)["freshness_macro_f1"]
    lines = [
        "| Variant | Freshness macro-F1 | Change | Recall fresh / semi / rotten "
        "| Produce macro-F1 | Best epoch | Minutes |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        recall = " / ".join(f"{value:.3f}" for value in row["recall"].values())
        # The single-task model never trained its produce head.
        produce = "n/a" if row["run"] == "abl_single_task" else f"{row['produce_macro_f1']:.3f}"
        change = "–" if row["run"] == REFERENCE else f"{row['freshness_macro_f1'] - reference:+.3f}"
        lines.append(
            f"| {LABELS[row['run']]} | {row['freshness_macro_f1']:.3f} | {change} | {recall} "
            f"| {produce} | {row['best_epoch']} of {row['epochs_run']} | {row['minutes']} |"
        )
    return "\n".join(lines) + "\n"


def plot_ablations(rows: list, output: Path) -> None:
    reference = next(r for r in rows if r["run"] == REFERENCE)["freshness_macro_f1"]
    names = [LABELS[row["run"]] for row in rows]
    values = [row["freshness_macro_f1"] for row in rows]
    colors = [
        GREY if row["run"] == REFERENCE else ORANGE if row["run"] == LEAKY else BLUE
        for row in rows
    ]
    figure, axis = plt.subplots(figsize=(10, 5.2))
    drawn = axis.barh(names, values, color=colors, height=0.65)
    texts = [
        f"{value:.3f}" if row["run"] == REFERENCE else f"{value:.3f}  ({value - reference:+.3f})"
        for row, value in zip(rows, values)
    ]
    axis.bar_label(drawn, labels=texts, padding=4, fontsize=9)
    axis.invert_yaxis()
    axis.set_xlim(0, 1.18)
    axis.set_xlabel("Validation freshness macro-F1")
    axis.set_title("One change at a time from the MobileNetV3 reference (one seed each)")
    axis.spines[["top", "right"]].set_visible(False)
    figure.text(
        0.01, 0.015,
        "* learning rate 0.003 instead of 0.0003.   "
        "The random split is scored on its own, leaky validation set.",
        fontsize=8, color="#555555",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()

    finished = [run for run in LABELS if (args.runs_dir / run / "val_metrics.json").exists()]
    missing = [run for run in LABELS if run not in finished]
    if missing:
        print(f"WARNING: no results for {missing}")
    rows = [collect_run(run, args.runs_dir, args.reports) for run in finished]
    # Reference first, then by score, with the leaky split kept apart at the end.
    rows.sort(key=lambda r: (r["run"] == LEAKY, r["run"] != REFERENCE, -r["freshness_macro_f1"]))

    (args.reports / "figures").mkdir(parents=True, exist_ok=True)
    (args.reports / "metrics" / "ablations.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.reports / "metrics" / "ablations.md").write_text(markdown_table(rows))
    plot_ablations(rows, args.reports / "figures" / "ablations.png")
    print(markdown_table(rows))


if __name__ == "__main__":
    main()
