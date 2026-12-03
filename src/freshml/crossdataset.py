"""Test trained models, unchanged, on FruQ-DB (the four produce types both share).

FruQ-DB frames come from time-lapse videos (Abayomi-Alli & Damaševičius, 2022,
CC BY 4.0, https://zenodo.org/records/7224690). "Mild" is read as semi-fresh.
Temperature and threshold come from our validation split; nothing is tuned here.

Usage:
    python -m freshml.crossdataset runs/mobilenetv3 runs/mobilenetv3_seed1 runs/mobilenetv3_seed2
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torchvision import transforms

from freshml import metrics
from freshml.data import FRESHNESS, PRODUCE, ProduceDataset
from freshml.evaluate import load_run, predict, spread
from freshml.plots import BLUE, GREY, STAGE_LABELS, confusion_figure, tidy
from freshml.transforms import IMAGENET_MEAN, IMAGENET_STD, build_transform

FOLDERS = {"BananaDB": "banana", "CucumberQ": "cucumber", "PapayaQ": "papaya", "tomatoQ": "tomato"}
STAGES = {"good": "fresh", "fresh": "fresh", "mild": "semi_fresh", "rotten": "rotten"}


def build_table(root: Path) -> pd.DataFrame:
    """One row per frame of the shared produce types."""
    rows = []
    for folder, produce in FOLDERS.items():
        for path in sorted((root / folder).rglob("*")):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            freshness = STAGES[path.parent.name.lower()]
            rows.append({"path": path.relative_to(root).as_posix(), "produce": produce,
                         "freshness": freshness, "group": folder, "split": "test"})
    if not rows:
        raise SystemExit(f"No FruQ-DB images under {root}")
    return pd.DataFrame(rows)


def measure(out: dict, temperature: float, threshold: float) -> dict:
    probs = metrics.probabilities(out["freshness_logits"], temperature)
    predicted, truth = probs.argmax(axis=1), out["freshness"]
    predicted_produce = out["produce_logits"].argmax(axis=1)
    per_produce = {}
    for name in FOLDERS.values():
        mine = out["produce"] == PRODUCE.index(name)
        report = metrics.classification_report(truth[mine], probs[mine], FRESHNESS)
        per_produce[name] = {
            "images": int(mine.sum()),
            "freshness_accuracy": report["accuracy"],
            "freshness_macro_f1": report["macro_f1"],
            "produce_recall": float((predicted_produce[mine] == PRODUCE.index(name)).mean()),
        }
    return {
        "images": len(truth),
        "freshness": metrics.classification_report(truth, probs, FRESHNESS),
        "produce_accuracy": float((predicted_produce == out["produce"]).mean()),
        "majority_class_accuracy": float(np.bincount(truth).max() / len(truth)),
        "calibration_after": metrics.reliability(truth, probs),
        "at_threshold": metrics.coverage_curve(truth, probs, [threshold])[0],
        "per_produce": per_produce,
    }


def comparison_figure(home: dict, away: dict, output: Path) -> None:
    """Same model, same produce types: our test split against FruQ-DB."""
    names = list(FOLDERS.values())
    positions = np.arange(len(names))
    figure, (stage, kind) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for axis, key, title in ((stage, "freshness_accuracy", "Freshness accuracy"),
                             (kind, "produce_recall", "Produce recall")):
        for offset, source, color, label in ((-0.2, home, GREY, "AgriFreshNET test"),
                                             (0.2, away, BLUE, "FruQ-DB")):
            bars = axis.bar(positions + offset, [source[n][key] for n in names], 0.4,
                            color=color, edgecolor="white", linewidth=1.5, label=label)
            axis.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
        axis.set_xticks(positions, [n.title() for n in names])
        axis.set(title=title, ylim=(0, 1.12))
        tidy(axis)
    handles, labels = stage.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=2, frameon=False)
    figure.suptitle("Cross-dataset test on the produce types both datasets share")
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="first one is the primary model")
    parser.add_argument("--images", type=Path,
                        default=Path("data/raw/fruqmulti/extracted/FruQ-multi"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()

    table = build_table(args.images)
    table_file = Path("data/processed/fruq.csv")
    table.to_csv(table_file, index=False)

    summary = json.loads((args.reports / "metrics.json").read_text())
    temperature, threshold = summary["temperature"], summary["uncertain_threshold"]
    results, squashed = [], []
    for run_dir in args.runs:
        model, config = load_run(run_dir)
        size = config["image_size"]
        # Main recipe: pad the wide frames to a square. Check: squash them instead.
        squash = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        for collected, transform in ((results, build_transform(size)), (squashed, squash)):
            dataset = ProduceDataset(table_file, args.images, "test", transform)
            # Each seed keeps the temperature and threshold of the primary model.
            collected.append(measure(predict(model, dataset), temperature, threshold))
        print(f"{run_dir.name}: macro-F1 padded {results[-1]['freshness']['macro_f1']:.3f}, "
              f"squashed {squashed[-1]['freshness']['macro_f1']:.3f}", flush=True)

    summary["cross_dataset"] = {
        "dataset": "FruQ-DB (FruQ-multi)",
        "produce": list(FOLDERS.values()),
        "primary": results[0],
        "seeds_macro_f1": spread([r["freshness"]["macro_f1"] for r in results]),
        "squashed_seeds_macro_f1": spread([r["freshness"]["macro_f1"] for r in squashed]),
    }
    (args.reports / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")

    confusion = confusion_figure({"splits": {"FruQ-DB": results[0]}}, "freshness",
                                 list(STAGE_LABELS.values()))
    confusion.savefig(args.reports / "figures" / "fruq_confusion.png", dpi=160)
    plt.close(confusion)
    if "test" in summary["splits"]:
        home_table = pd.read_csv(args.reports / "predictions" / "test.csv")
        home = {
            name: {
                "freshness_accuracy": float(
                    (rows.predicted_freshness == rows.freshness).mean()),
                "produce_recall": float((rows.predicted_produce == name).mean()),
            }
            for name, rows in home_table.groupby("produce")
        }
        comparison_figure(home, results[0]["per_produce"],
                          args.reports / "figures" / "fruq_comparison.png")
    print(json.dumps({k: results[0][k] for k in ("images", "produce_accuracy",
                                                 "majority_class_accuracy", "at_threshold",
                                                 "per_produce")}, indent=2))


if __name__ == "__main__":
    main()
