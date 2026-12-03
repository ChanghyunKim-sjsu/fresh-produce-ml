# Fresh Produce Freshness & Shelf-Life Classifier

Classify a photo of a fruit or vegetable as **Fresh / Semi-Fresh / Rotten**, estimate its remaining shelf-life range, and show a Grad-CAM explanation.

**Status:** in development. Data understanding done; no trained model or results yet.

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

## Data

Images are not stored in this repository.

- **AgriFreshNET Freshness and Shelf-Life Image Dataset** — Fouzia Risdin, Hafsha Salauddin, Tasniya Aziza Tufa, Md Jakir Hossain. Mendeley Data, v1. DOI: [10.17632/42m5tb7yv9.1](https://data.mendeley.com/datasets/42m5tb7yv9/1). License: CC BY 4.0.
- **FruQ-DB** (cross-dataset test only) — [Zenodo record 7224690](https://zenodo.org/records/7224690). License to be verified before use.
