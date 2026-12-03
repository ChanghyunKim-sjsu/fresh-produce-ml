"""Figures of the evaluation, drawn from reports/metrics.json and cached outputs.

Usage:
    python -m freshml.plots
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.manifold import TSNE
from sklearn.metrics import precision_recall_curve, roc_curve
from torch.utils.tensorboard import SummaryWriter

from freshml.data import FRESHNESS, PRODUCE
from freshml.metrics import probabilities

# Fixed colour per freshness stage in every figure (checked for colour-blind
# separation); legends and direct labels carry the identity too.
STAGE_COLORS = {"fresh": "#2a78d6", "semi_fresh": "#eb6834", "rotten": "#1baf7a"}
STAGE_LABELS = {"fresh": "Fresh", "semi_fresh": "Semi-fresh", "rotten": "Rotten"}
BLUE, GREY = "#2a78d6", "#9a9a9a"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9ec5f4", "#2a78d6", "#0d366b"])


def tidy(axis, grid: str | None = "y") -> None:
    axis.spines[["top", "right"]].set_visible(False)
    if grid:
        axis.grid(axis=grid, color="#e5e5e5", linewidth=0.8)
        axis.set_axisbelow(True)


def confusion_figure(summary: dict, task: str, labels: list) -> plt.Figure:
    """Row-normalised confusion matrix for every evaluated split."""
    splits = list(summary["splits"])
    size = 4.2 if len(labels) == 3 else 6.2
    figure, axes = plt.subplots(
        1, len(splits), figsize=(size * len(splits) + 1, size), squeeze=False,
        layout="constrained",
    )
    for axis, split in zip(axes[0], splits):
        counts = np.array(summary["splits"][split][task]["confusion"])
        share = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        image = axis.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i, j in np.ndindex(share.shape):
            if len(labels) == 3 or counts[i, j]:
                text = f"{share[i, j]:.2f}\n({counts[i, j]})" if len(labels) == 3 else f"{share[i, j]:.2f}"
                axis.text(j, i, text, ha="center", va="center", fontsize=9 if len(labels) == 3 else 7,
                          color="white" if share[i, j] > 0.55 else "#111111")
        axis.set_xticks(range(len(labels)), labels, rotation=0 if len(labels) == 3 else 45,
                        ha="center" if len(labels) == 3 else "right")
        axis.set_yticks(range(len(labels)), labels)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        name = split.title() if split.islower() else split  # keep names such as FruQ-DB
        axis.set_title(f"{name} ({summary['splits'][split]['images']} images)")
    figure.colorbar(image, ax=axes[0].tolist(), shrink=0.8, label="Share of the true class")
    figure.suptitle(f"{task.title()} confusion matrix")
    return figure


def curves_figure(summary: dict, outputs: dict, split: str) -> plt.Figure:
    """One-vs-rest ROC and precision-recall curves for the freshness stages."""
    out = outputs[split]
    probs = probabilities(out["freshness_logits"], summary["temperature"])
    figure, (roc, pr) = plt.subplots(1, 2, figsize=(11, 4.8))
    for index, stage in enumerate(FRESHNESS):
        positive = out["freshness"] == index
        scores = summary["splits"][split]["freshness"]["per_class"][stage]
        color, name = STAGE_COLORS[stage], STAGE_LABELS[stage]
        false_positive, true_positive, _ = roc_curve(positive, probs[:, index])
        roc.plot(false_positive, true_positive, color=color, linewidth=2,
                 label=f"{name} (AUC {scores['roc_auc']:.3f})")
        precision, recall, _ = precision_recall_curve(positive, probs[:, index])
        pr.plot(recall, precision, color=color, linewidth=2,
                label=f"{name} (AP {scores['pr_auc']:.3f})")
        pr.axhline(positive.mean(), color=color, linewidth=0.8, linestyle=":")
    roc.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1)
    roc.set(title="ROC (one vs rest)", xlabel="False positive rate", ylabel="True positive rate")
    pr.set(title="Precision-recall (dotted = chance)", xlabel="Recall", ylabel="Precision",
           ylim=(0, 1.02))
    for axis in (roc, pr):
        tidy(axis)
        axis.legend(frameon=False, loc="lower right" if axis is roc else "lower left")
    figure.suptitle(f"Freshness ranking quality, {split} split")
    figure.tight_layout()
    return figure


def reliability_figure(summary: dict) -> plt.Figure:
    splits = list(summary["splits"])
    figure, axes = plt.subplots(len(splits), 2, figsize=(9, 4.2 * len(splits)), squeeze=False,
                                sharex=True, sharey=True)
    for row, split in zip(axes, splits):
        for axis, key, title in zip(row, ("calibration_before", "calibration_after"),
                                    ("before", "after temperature scaling")):
            data = summary["splits"][split][key]
            lows = [b["bin_low"] for b in data["bins"]]
            axis.bar(lows, [b["accuracy"] for b in data["bins"]], width=0.1, align="edge",
                     color=BLUE, edgecolor="white", linewidth=1.5, label="Accuracy in bin")
            axis.plot([0, 1], [0, 1], color="#333333", linestyle="--", linewidth=1,
                      label="Perfect calibration")
            for b in data["bins"]:
                axis.text(b["bin_low"] + 0.05, 0.02, str(b["count"]), ha="center", fontsize=7,
                          color="white" if b["accuracy"] > 0.1 else "#333333")
            axis.set_title(f"{split.title()}, {title}: ECE {data['ece']:.3f}")
            axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="Accuracy")
            tidy(axis)
    axes[0, 0].legend(frameon=False, loc="upper left")
    figure.suptitle("Reliability (numbers = images per bin)")
    figure.tight_layout()
    return figure


def coverage_figure(summary: dict) -> plt.Figure:
    """Two panels on the same threshold axis: answered share and accuracy."""
    splits = list(summary["splits"])
    styles = {"val": (GREY, "Validation"), "test": (BLUE, "Test")}
    figure, (coverage, accuracy) = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    for split in splits:
        color, name = styles[split]
        curve = [r for r in summary["splits"][split]["coverage_curve"] if r["accuracy"] is not None]
        x = [r["threshold"] for r in curve]
        coverage.plot(x, [r["coverage"] for r in curve], color=color, linewidth=2, label=name)
        accuracy.plot(x, [r["accuracy"] for r in curve], color=color, linewidth=2, label=name)
    threshold = summary["uncertain_threshold"]
    for axis, title in ((coverage, "Share of images answered"), (accuracy, "Accuracy of answers")):
        if threshold is not None:
            axis.axvline(threshold, color="#333333", linestyle="--", linewidth=1)
        axis.set(title=title, xlabel="Confidence threshold", xlim=(0.33, 1), ylim=(0, 1.02))
        tidy(axis)
    accuracy.axhline(summary["target_answered_accuracy"], color=GREY, linestyle=":", linewidth=1)
    coverage.legend(frameon=False, loc="lower left")
    figure.suptitle(f"'Uncertain' output (dashed: threshold {threshold} chosen on validation)")
    figure.tight_layout()
    return figure


def per_produce_figure(summary: dict, split: str) -> plt.Figure:
    data = summary["splits"][split]["per_produce"]
    names = sorted(data, key=lambda n: data[n]["freshness_accuracy"], reverse=True)
    figure, (fresh, kind) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    labels = [f"{n.title()} ({data[n]['images']})" for n in names]
    for axis, key, title in ((fresh, "freshness_accuracy", "Freshness accuracy"),
                             (kind, "produce_recall", "Produce recall")):
        bars = axis.barh(labels, [data[n][key] for n in names], color=BLUE, height=0.65)
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        axis.set(title=title, xlim=(0, 1.12))
        tidy(axis, grid="x")
    overall = summary["splits"][split]["freshness"]["accuracy"]
    fresh.axvline(overall, color="#333333", linestyle="--", linewidth=1)
    fresh.invert_yaxis()
    figure.suptitle(f"By produce type, {split} split (images in brackets; dashed = overall)")
    figure.tight_layout()
    return figure


def tsne_figure(outputs: dict, split: str, seed: int = 42) -> plt.Figure:
    """t-SNE of backbone embeddings: one panel per produce type, coloured by stage."""
    out = outputs[split]
    points = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(
        out["embeddings"]
    )
    figure, axes = plt.subplots(2, 4, figsize=(14, 7.4), sharex=True, sharey=True)
    for index, (axis, produce) in enumerate(zip(axes.flat, PRODUCE)):
        mine = out["produce"] == index
        axis.scatter(*points[~mine].T, s=5, color="#dddddd", linewidths=0)
        for stage_index, stage in enumerate(FRESHNESS):
            chosen = mine & (out["freshness"] == stage_index)
            axis.scatter(*points[chosen].T, s=11, color=STAGE_COLORS[stage],
                         linewidths=0, label=STAGE_LABELS[stage])
        axis.set_title(produce.title())
        axis.set_xticks([])
        axis.set_yticks([])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=3, frameon=False, markerscale=2)
    figure.suptitle(f"t-SNE of image embeddings, {split} split (grey = other produce)")
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    return figure


def seeds_figure(summary: dict) -> plt.Figure:
    """Each seed as a dot, with the session-bootstrap interval of the primary model."""
    splits = list(summary["splits"])
    figure, axis = plt.subplots(figsize=(8, 1.3 + 0.9 * len(splits)))
    for row, split in enumerate(splits):
        values = summary["seeds"][split]["macro_f1"]["values"]
        interval = summary["splits"][split]["macro_f1_interval"]
        axis.plot([interval["low"], interval["high"]], [row, row], color=GREY, linewidth=6,
                  alpha=0.45, solid_capstyle="round",
                  label="95% interval over sessions (primary seed)" if row == 0 else None)
        axis.scatter(values, [row] * len(values), s=60, color=BLUE, edgecolor="white",
                     zorder=3, label="One seed" if row == 0 else None)
        axis.text(interval["high"] + 0.012, row,
                  f"mean {summary['seeds'][split]['macro_f1']['mean']:.3f}", va="center", fontsize=9)
    axis.set_yticks(range(len(splits)), [s.title() for s in splits])
    axis.set_ylim(len(splits) - 0.4, -0.6)
    axis.set(xlim=(0.4, 1.0), xlabel="Freshness macro-F1")
    axis.set_title("Seed noise is small next to the uncertainty from few sessions"
                   if _sessions_dominate(summary) else "Seeds and session uncertainty")
    tidy(axis, grid="x")
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.35), ncols=2)
    figure.tight_layout()
    return figure


def _sessions_dominate(summary: dict) -> bool:
    """True when, on every split, the interval is over 3x wider than the seed range."""
    for split, result in summary["splits"].items():
        values = summary["seeds"][split]["macro_f1"]["values"]
        interval = result["macro_f1_interval"]
        if len(values) < 2 or interval["high"] - interval["low"] <= 3 * (max(values) - min(values)):
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--cache", type=Path, default=Path("runs/eval"))
    args = parser.parse_args()

    summary = json.loads((args.reports / "metrics.json").read_text())
    outputs = {split: dict(np.load(args.cache / f"{split}.npz")) for split in summary["splits"]}
    main_split = "test" if "test" in outputs else "val"

    figures = {
        "confusion_freshness": confusion_figure(summary, "freshness",
                                                [STAGE_LABELS[s] for s in FRESHNESS]),
        "confusion_produce": confusion_figure(summary, "produce", [p.title() for p in PRODUCE]),
        "roc_pr": curves_figure(summary, outputs, main_split),
        "reliability": reliability_figure(summary),
        "coverage": coverage_figure(summary),
        "per_produce": per_produce_figure(summary, main_split),
        "tsne": tsne_figure(outputs, main_split),
        "seeds": seeds_figure(summary),
    }
    (args.reports / "figures").mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(args.cache / "tensorboard")
    for name, figure in figures.items():
        figure.savefig(args.reports / "figures" / f"{name}.png", dpi=160)
        writer.add_figure(f"evaluation/{name}", figure)  # also closes the figure
    for split, result in summary["splits"].items():
        writer.add_scalar(f"evaluation_macro_f1/{split}", result["freshness"]["macro_f1"])
    writer.close()
    print(f"wrote {len(figures)} figures (main split: {main_split})")


if __name__ == "__main__":
    main()
