"""Turn a trained run into a model package the app can serve.

A package is a folder ``models/<version>/`` holding the weights (``best.pt``)
and ``model.json``. The temperature and the "uncertain" threshold are fitted on
the validation split while packaging, so they always belong to these weights.

Usage:
    python -m freshml.registry runs/mobilenetv3 --version v1
"""

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from freshml import metrics
from freshml.data import FRESHNESS, PRODUCE, ProduceDataset
from freshml.evaluate import load_run, predict
from freshml.transforms import build_transform

VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def matching_test_results(report_file: Path, temperature: float, val_accuracy: float):
    """Per-produce test results from a report, only if it describes these weights.

    The report is accepted when its temperature and validation accuracy agree with
    what we just measured. Otherwise it belongs to another model.
    """
    if not report_file.is_file():
        return None
    report = json.loads(report_file.read_text())
    test, val = report.get("splits", {}).get("test"), report.get("splits", {}).get("val")
    if not test or not val:
        return None
    same = (abs(report["temperature"] - temperature) < 0.01
            and abs(val["freshness"]["accuracy"] - val_accuracy) < 0.005)
    return {"split": "test", "per_produce": test["per_produce"]} if same else None


def write_package(run_dir: Path, models_dir: Path, version: str, details: dict,
                  force: bool = False) -> Path:
    """Copy the weights next to a ``model.json`` describing them."""
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"Version {version!r} may use letters, digits, '.', '_' and '-' only")
    target = models_dir / version
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists; pick another version or pass --force")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run_dir / "best.pt", target / "best.pt")
    card = {
        "version": version,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run_dir.name,
        "weights_sha256": hashlib.sha256((target / "best.pt").read_bytes()).hexdigest(),
        "classes": {"freshness": list(FRESHNESS), "produce": list(PRODUCE)},
        **details,
    }
    (target / "model.json").write_text(json.dumps(card, indent=2) + "\n")
    return target


def list_packages(models_dir: Path) -> list:
    """Model cards of all packages, newest first."""
    cards = [json.loads(path.read_text()) for path in models_dir.glob("*/model.json")]
    return sorted(cards, key=lambda card: card["created"], reverse=True)


def package_run(run_dir: Path, models_dir: Path, version: str, report: Path,
                force: bool = False) -> tuple[Path, dict]:
    """Measure a run on validation and write it as a package."""
    model, config = load_run(run_dir)
    dataset = ProduceDataset(config["split_file"], config["image_root"], "val",
                             build_transform(config["image_size"]))
    out = predict(model, dataset)
    temperature = metrics.fit_temperature(out["freshness_logits"], out["freshness"])
    probs = metrics.probabilities(out["freshness_logits"], temperature)
    scores = metrics.classification_report(out["freshness"], probs, FRESHNESS)
    details = {
        "model": config["model"],
        "image_size": config["image_size"],
        "temperature": temperature,
        "uncertain_threshold": metrics.choose_threshold(
            metrics.coverage_curve(out["freshness"], probs)),
        "validation": {"images": len(dataset), "macro_f1": scores["macro_f1"],
                       "accuracy": scores["accuracy"]},
        "track_record": matching_test_results(report, temperature, scores["accuracy"]),
        "config": config,
    }
    return write_package(run_dir, models_dir, version, details, force), details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--report", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--force", action="store_true", help="overwrite an existing version")
    args = parser.parse_args()

    target, details = package_run(args.run_dir, args.models, args.version, args.report,
                                  args.force)
    scores, threshold = details["validation"], details["uncertain_threshold"]
    print(f"packaged {target}: val macro-F1 {scores['macro_f1']:.3f}, "
          f"temperature {details['temperature']:.3f}, threshold {threshold}")
    if threshold is None:
        print("WARNING: no threshold reaches the target accuracy; "
              "the app will answer 'uncertain' for every photo.")
    if details["track_record"] is None:
        print(f"note: {args.report} does not describe these weights; no test results attached")


if __name__ == "__main__":
    main()
