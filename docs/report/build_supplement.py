"""Build the supplementary material as docs/report/supplementary.docx.

    python docs/report/build_supplement.py
"""

import re
import textwrap

import pandas as pd
import yaml
from common import FIGURES, ROOT, STAGES, Writer, cloud_run, results

HERE = ROOT / "docs" / "report"


def decision_rows() -> list:
    """Numbered rows of the decision log: (number, choice, why, alternative)."""
    rows = []
    for line in (ROOT / "docs" / "decisions.md").read_text().splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0].isdigit():
            rows.append([re.sub(r"[~`*]", "", cell) for cell in cells])
    return sorted(rows, key=lambda row: int(row[0]))


def main() -> None:
    data = results()
    ev = data["eval"]
    doc = Writer()
    doc.title("Supplementary Material", "Freshness classification of fruit and vegetables\n"
              "Changhyun Kim")

    doc.h1("S1. Reproducing the results")
    doc.p("Environment: Python 3.11 with the versions in requirements-lock.txt, on an Apple M3 laptop "
          "(16 GB). Seeds are set for Python, NumPy and PyTorch; results on other hardware may differ "
          "slightly.")
    doc.code("pip install -e \".[dev,docs]\"\n"
             "python -m freshml.manifest \"data/raw/agrifreshnet/extracted/Processed Data\" "
             "data/processed/manifest.csv\n"
             "python -m freshml.split data/processed/manifest.csv data/splits\n"
             "python -m freshml.train configs/mobilenetv3.yaml\n"
             "python -m freshml.evaluate runs/mobilenetv3 runs/mobilenetv3_seed1 "
             "runs/mobilenetv3_seed2 --test\n"
             "python -m freshml.plots\n"
             "python -m freshml.registry runs/mobilenetv3 --version v1\n"
             "uvicorn api.main:create_app --factory --port 8000")

    doc.h1("S2. Reference configuration")
    reference = yaml.safe_load((ROOT / "configs" / "mobilenetv3.yaml").read_text())
    doc.table(["Key", "Value"], [[key, value] for key, value in reference.items()],
              "configs/mobilenetv3.yaml.", widths=[2.2, 4.3])

    doc.h1("S3. Data")
    split = pd.read_csv(ROOT / "data" / "splits" / "session.csv")
    counts = split.groupby(["produce", "freshness", "split"]).size()
    sessions = split.groupby(["produce", "freshness", "split"]).group.nunique()
    rows = []
    for produce in sorted(split.produce.unique()):
        for stage, name in STAGES.items():
            rows.append([produce.title(), name] + [
                f"{counts.get((produce, stage, part), 0)} ({sessions.get((produce, stage, part), 0)})"
                for part in ("train", "val", "test")])
    doc.table(["Produce", "Stage", "Train", "Validation", "Test"], rows,
              "Photos per cell, with the number of capture sessions in brackets.")
    from freshml.shelf_life import DAYS_SINCE_HARVEST
    doc.table(["Produce", "Fresh", "Semi-fresh", "Rotten"], [
        [produce.title()] + [f"{low}-{high}" for low, high in
                             (stages[s] for s in STAGES)]
        for produce, stages in DAYS_SINCE_HARVEST.items()],
        "Shelf-life lookup: days since harvest from the dataset's class names.")

    doc.h1("S4. All comparison runs (validation)")
    for title, rows in (("Models", data["backbones"]), ("Ablations", data["ablations"]),
                        ("Hyperparameters", data["tuning"])):
        doc.table(["Run", "Macro-F1", "Accuracy", "Produce F1", "Best/run epochs", "Minutes"], [
            [row.get("label", row["name"]), f"{row['freshness_macro_f1']:.3f}",
             f"{row['freshness_accuracy']:.3f}",
             "n/a" if row["run"] == "abl_single_task" else f"{row['produce_macro_f1']:.3f}",
             f"{row['best_epoch']}/{row['epochs_run']}", row["minutes"]] for row in rows],
            f"{title}.", widths=[2.5, 0.8, 0.8, 0.8, 0.9, 0.7])
    doc.p("Training minutes include time the laptop was busy with other work and are not a benchmark.")

    doc.h1("S5. Seeds and per-type test results")
    seeds = ev["seeds"]
    doc.table(["Split", "Seed 42", "Seed 1", "Seed 2", "Mean", "Std"], [
        [part, *(f"{v:.3f}" for v in seeds[key]["macro_f1"]["values"]),
         f"{seeds[key]['macro_f1']['mean']:.3f}", f"{seeds[key]['macro_f1']['std']:.3f}"]
        for part, key in (("Validation", "val"), ("Test", "test"))], "Macro-F1 over three seeds.")
    test = ev["splits"]["test"]
    doc.table(["Produce", "Images", "Freshness accuracy", "Produce recall"], [
        [name.title(), row["images"], f"{row['freshness_accuracy']:.3f}",
         f"{row['produce_recall']:.3f}"] for name, row in test["per_produce"].items()],
        "Test results by produce type.")
    doc.figure(FIGURES / "confusion_produce.png", "Produce confusion matrices.")
    doc.figure(FIGURES / "benchmark.png", "CPU latency and model size.", width=5.5)

    doc.h1("S6. Decision log")
    doc.table(["#", "Decision", "Why", "Alternative"], decision_rows(),
              "From docs/decisions.md. Entries 5 and 9 were later replaced by entries 37 and 12.",
              widths=[0.4, 2.3, 2.2, 1.6])
    doc.h1("S7. Cloud runs")
    cloud = cloud_run()
    log = (ROOT / "docs" / "cloud" / f"run-{cloud['id']}" / "job-log.txt").read_text()
    doc.p(f"Log of the Cloud Run retraining job, run {cloud['id']} (times in UTC):")
    doc.code("\n".join(textwrap.fill(line.replace("\t", " "), 88, subsequent_indent="    ")
                       for line in log.splitlines() if "mount-id" not in line))
    captions = {"build": "Cloud Build history.", "job": "Cloud Run job execution and logs.",
                "bucket": "Cloud Storage bucket.", "service": "Cloud Run web service."}
    for name, caption in captions.items():
        shot = ROOT / "docs" / "cloud" / f"{name}.png"
        if shot.exists():
            doc.figure(shot, caption)
    doc.save(HERE / "supplementary.docx")


if __name__ == "__main__":
    main()
