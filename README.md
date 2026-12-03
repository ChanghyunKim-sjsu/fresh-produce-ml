# Fresh Produce Freshness & Shelf-Life Classifier

Classify a photo of a fruit or vegetable as **Fresh / Semi-Fresh / Rotten**, estimate its remaining shelf-life range, and show a Grad-CAM explanation.

**Status:** in development. Modeling ([results](docs/crisp-dm/04_modeling.md)) and evaluation ([results](docs/crisp-dm/05_evaluation.md)) are done. No web app or deployment yet.

## Main finding so far

How good the model looks depends on how it is tested:

| Test | Freshness macro-F1 |
|---|---|
| Random file split (leaky; validation) | 0.995 |
| Photos of one capture session kept together (test) | 0.713 |
| Another dataset, FruQ-DB, same produce types (mean of 3 seeds) | 0.410 |

The dataset ships with augmented copies and burst photos, so a random split lets the model see near-copies of the images it is tested on. The model also does not transfer well to another source of photos. It should not be relied on for real food-safety decisions.

![Ablation scores](reports/figures/ablations.png)

## Setup

Requires Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Train

Download `Processed Data.zip` from the dataset page, unzip it into `data/raw/agrifreshnet/extracted/`, then:

```bash
python -m freshml.manifest "data/raw/agrifreshnet/extracted/Processed Data" data/processed/manifest.csv
python -m freshml.train configs/baseline.yaml      # also: mobilenetv3.yaml, efficientnet_b0.yaml
```

The split files in `data/splits/` are already committed.

## Evaluate

```bash
python -m freshml.evaluate runs/mobilenetv3 --test   # writes reports/metrics.json
python -m freshml.plots                              # figures in reports/figures/
python -m freshml.gallery runs/mobilenetv3           # Grad-CAM galleries
tensorboard --logdir runs
```

## Data

Images are not stored in this repository.

- **AgriFreshNET Freshness and Shelf-Life Image Dataset** — Fouzia Risdin, Hafsha Salauddin, Tasniya Aziza Tufa, Md Jakir Hossain. Mendeley Data, v1. DOI: [10.17632/42m5tb7yv9.1](https://data.mendeley.com/datasets/42m5tb7yv9/1). License: CC BY 4.0.
- **FruQ-DB** (cross-dataset test only) — [Zenodo record 7224690](https://zenodo.org/records/7224690). License: CC BY 4.0 (Abayomi-Alli and Damaševičius). The cross-dataset test uses `FruQ-multi.zip`.
