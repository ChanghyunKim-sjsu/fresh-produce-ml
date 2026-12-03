"""Evaluate trained runs and write the single metrics file everything else reads.

Temperature and the "uncertain" threshold are fitted on validation only. The test
split is read only when ``--test`` is given.

Usage:
    python -m freshml.evaluate runs/mobilenetv3 runs/mobilenetv3_seed1 \
        runs/mobilenetv3_seed2 --test
The first run is the primary model (detailed metrics, figures, deployment).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from freshml import metrics
from freshml.data import FRESHNESS, PRODUCE, ProduceDataset
from freshml.models import build_model
from freshml.transforms import build_transform
from freshml.utils import get_device


def load_run(run_dir: Path, device=None):
    """Rebuild the model of a run from its best checkpoint."""
    device = device or get_device()
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = build_model(config["model"], pretrained=False, dropout=config["dropout"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), config


@torch.no_grad()
def predict(model, dataset: ProduceDataset, batch_size: int = 64) -> dict:
    """Logits, labels and backbone embeddings for every image, in table order."""
    device = next(model.parameters()).device
    outputs = {key: [] for key in ("freshness_logits", "produce_logits", "embeddings",
                                   "freshness", "produce")}
    # Containers with little shared memory set FRESHML_WORKERS=0.
    workers = int(os.environ.get("FRESHML_WORKERS", "2"))
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    for images, freshness, produce in loader:
        embeddings = model.backbone(images.to(device))
        outputs["embeddings"].append(embeddings.cpu().numpy())
        outputs["freshness_logits"].append(model.freshness_head(embeddings).cpu().numpy())
        outputs["produce_logits"].append(model.produce_head(embeddings).cpu().numpy())
        outputs["freshness"].append(freshness.numpy())
        outputs["produce"].append(produce.numpy())
    return {key: np.concatenate(value) for key, value in outputs.items()}


def describe(out: dict, groups: np.ndarray, temperature: float, threshold) -> dict:
    """All measures for one model on one split."""
    probs = metrics.probabilities(out["freshness_logits"], temperature)
    produce_probs = metrics.probabilities(out["produce_logits"])
    truth, predicted = out["freshness"], probs.argmax(axis=1)
    predicted_produce = produce_probs.argmax(axis=1)

    per_produce = {}
    for index, name in enumerate(PRODUCE):
        mine = out["produce"] == index
        if mine.any():
            per_produce[name] = {
                "images": int(mine.sum()),
                "freshness_accuracy": float((predicted[mine] == truth[mine]).mean()),
                "produce_recall": float((predicted_produce[mine] == index).mean()),
            }

    result = {
        "images": len(truth),
        "freshness": metrics.classification_report(truth, probs, FRESHNESS),
        "produce": metrics.classification_report(out["produce"], produce_probs, PRODUCE),
        "per_produce": per_produce,
        "shelf_life_lookup_accuracy": float(
            ((predicted == truth) & (predicted_produce == out["produce"])).mean()
        ),
        "majority_class_accuracy": float(np.bincount(truth).max() / len(truth)),
        "calibration_before": metrics.reliability(
            truth, metrics.probabilities(out["freshness_logits"])
        ),
        "calibration_after": metrics.reliability(truth, probs),
        "coverage_curve": metrics.coverage_curve(truth, probs),
        "macro_f1_interval": metrics.group_bootstrap(truth, predicted, groups, len(FRESHNESS)),
    }
    if threshold is not None:
        result["at_threshold"] = metrics.coverage_curve(truth, probs, [threshold])[0]
    return result


def spread(values: list) -> dict:
    return {
        "values": [float(v) for v in values],
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }


def save_predictions(out, table, temperature, path: Path) -> None:
    probs = metrics.probabilities(out["freshness_logits"], temperature)
    frame = table[["path", "produce", "freshness", "group"]].copy()
    frame["predicted_freshness"] = [FRESHNESS[i] for i in probs.argmax(axis=1)]
    frame["confidence"] = probs.max(axis=1).round(4)
    frame["predicted_produce"] = [PRODUCE[i] for i in out["produce_logits"].argmax(axis=1)]
    for i, name in enumerate(FRESHNESS):
        frame[f"p_{name}"] = probs[:, i].round(5)
    frame.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path, help="first one is the primary model")
    parser.add_argument("--test", action="store_true", help="also evaluate the test split")
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--cache", type=Path, default=Path("runs/eval"))
    args = parser.parse_args()

    splits = ["val", "test"] if args.test else ["val"]
    args.cache.mkdir(parents=True, exist_ok=True)
    (args.reports / "predictions").mkdir(parents=True, exist_ok=True)

    summary = {"classes": {"freshness": FRESHNESS, "produce": PRODUCE}, "splits": {}}
    per_run = {split: [] for split in splits}
    for position, run_dir in enumerate(args.runs):
        model, config = load_run(run_dir)
        temperature, threshold = 1.0, None
        for split in splits:  # val first: it fixes temperature and threshold
            dataset = ProduceDataset(
                config["split_file"], config["image_root"], split,
                build_transform(config["image_size"]),
            )
            out = predict(model, dataset)
            if split == "val":
                temperature = metrics.fit_temperature(out["freshness_logits"], out["freshness"])
                curve = metrics.coverage_curve(
                    out["freshness"], metrics.probabilities(out["freshness_logits"], temperature)
                )
                threshold = metrics.choose_threshold(curve)
            result = describe(out, dataset.table["group"].to_numpy(), temperature, threshold)
            per_run[split].append(result)
            if position == 0:
                summary["splits"][split] = result
                save_predictions(out, dataset.table, temperature,
                                 args.reports / "predictions" / f"{split}.csv")
                np.savez_compressed(args.cache / f"{split}.npz", **out)
        if position == 0:
            summary["primary_run"] = run_dir.name
            summary["model"] = config["model"]
            summary["image_size"] = config["image_size"]
            summary["temperature"] = temperature
            summary["uncertain_threshold"] = threshold
            summary["target_answered_accuracy"] = metrics.TARGET_ANSWERED_ACCURACY

    summary["seeds"] = {
        split: {
            "runs": [run.name for run in args.runs],
            "macro_f1": spread([r["freshness"]["macro_f1"] for r in results]),
            "accuracy": spread([r["freshness"]["accuracy"] for r in results]),
        }
        for split, results in per_run.items()
    }
    (args.reports / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")

    for split in splits:
        primary, seeds = summary["splits"][split], summary["seeds"][split]
        interval = primary["macro_f1_interval"]
        print(
            f"{split}: macro-F1 {primary['freshness']['macro_f1']:.3f} "
            f"[{interval['low']:.3f}, {interval['high']:.3f}] "
            f"accuracy {primary['freshness']['accuracy']:.3f} | seeds "
            f"{np.round(seeds['macro_f1']['values'], 3).tolist()} mean {seeds['macro_f1']['mean']:.3f} | "
            f"ECE {primary['calibration_before']['ece']:.3f} -> {primary['calibration_after']['ece']:.3f} | "
            f"at threshold: {primary.get('at_threshold')}"
        )
    print(f"temperature {summary['temperature']:.3f}, threshold {summary['uncertain_threshold']}")


if __name__ == "__main__":
    main()
