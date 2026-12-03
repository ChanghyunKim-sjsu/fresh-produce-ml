# Fresh Produce Freshness & Shelf-Life Classifier

Classify a photo of a fruit or vegetable as **Fresh / Semi-Fresh / Rotten**, estimate its remaining shelf-life range, and show a Grad-CAM explanation.

**Status:** in development. Three models compared on the validation split ([results](docs/crisp-dm/04_modeling.md)); the test split has not been used.

- Plan: [PROJECT_PLAN.md](PROJECT_PLAN.md)
- Decisions and their reasons: [docs/decisions.md](docs/decisions.md)
- CRISP-DM artifacts: [docs/crisp-dm/](docs/crisp-dm/)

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

## Data

Images are not stored in this repository.

- **AgriFreshNET Freshness and Shelf-Life Image Dataset** — Fouzia Risdin, Hafsha Salauddin, Tasniya Aziza Tufa, Md Jakir Hossain. Mendeley Data, v1. DOI: [10.17632/42m5tb7yv9.1](https://data.mendeley.com/datasets/42m5tb7yv9/1). License: CC BY 4.0.
- **FruQ-DB** (cross-dataset test only) — [Zenodo record 7224690](https://zenodo.org/records/7224690). License to be verified before use.
