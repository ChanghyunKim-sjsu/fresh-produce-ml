"""Retraining job: fetch data, train, evaluate on validation, package, store.

The bucket is mounted as a folder (Cloud Storage volume on Cloud Run, or any
directory with ``docker run -v``), so no cloud library is needed.

    python infra/train_job.py --bucket /mnt/bucket

Reads   <bucket>/data/agrifreshnet-processed.zip
Writes  <bucket>/runs/<id>/    weights, history, TensorBoard logs, metrics, figures
        <bucket>/models/<id>/  model package the web app can serve
The test split is not read.
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

from freshml.registry import package_run
from freshml.train import train

ARCHIVE = "data/agrifreshnet-processed.zip"
# Published by Mendeley for AgriFreshNET v1, "Processed Data.zip".
ARCHIVE_SHA256 = "6607a48bf2817f9dfc8d4a1c32ce663c1d8308b4b1251e9bf65f074fcac53f11"
EXTRACT_TO = Path("data/raw/agrifreshnet/extracted")


def fetch_data(bucket: Path, work: Path) -> None:
    local = work / "dataset.zip"
    shutil.copyfile(bucket / ARCHIVE, local)
    digest = hashlib.sha256()
    with local.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise SystemExit("The dataset archive does not match the published checksum.")
    with zipfile.ZipFile(local) as archive:
        archive.extractall(EXTRACT_TO)
    local.unlink()


def run(*command: str) -> None:
    subprocess.run([sys.executable, "-m", *command], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bucket", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/cloud/retrain.yaml"))
    parser.add_argument("--epochs", type=int, help="override, for a quick trial")
    parser.add_argument("--work", type=Path, default=Path("/tmp/retrain"))
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = args.work / "runs" / run_id
    run_dir.mkdir(parents=True)

    print(f"[1/5] fetching data (run {run_id})", flush=True)
    fetch_data(args.bucket, args.work)

    print("[2/5] training", flush=True)
    config = yaml.safe_load(args.config.read_text())
    if args.epochs:
        config["epochs"] = args.epochs
    train(config, run_dir)

    print("[3/5] evaluating on the validation split", flush=True)
    reports, cache = run_dir / "reports", run_dir / "eval"
    run("freshml.evaluate", str(run_dir), "--reports", str(reports), "--cache", str(cache))
    run("freshml.plots", "--reports", str(reports), "--cache", str(cache))

    print("[4/5] packaging the model", flush=True)
    package, details = package_run(run_dir, args.work / "models", run_id,
                                   reports / "metrics.json")

    print("[5/5] storing results", flush=True)
    shutil.copytree(run_dir, args.bucket / "runs" / run_id, copy_function=shutil.copyfile)
    shutil.copytree(package, args.bucket / "models" / run_id, copy_function=shutil.copyfile)
    scores = details["validation"]
    print(f"done: run {run_id}, val freshness macro-F1 {scores['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
