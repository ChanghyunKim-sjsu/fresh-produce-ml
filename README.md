# Fresh Produce Freshness & Shelf-Life Classifier

Classify a photo of a fruit or vegetable as **Fresh / Semi-Fresh / Rotten**, estimate its remaining shelf-life range, and show a Grad-CAM explanation.

**Status:** modeling ([results](docs/crisp-dm/04_modeling.md)), evaluation ([results](docs/crisp-dm/05_evaluation.md)) and the [web app](#run-the-web-app) are done, and it is deployed on Google Cloud.

**Live app:** https://freshness-web-500935390613.us-west1.run.app (the first visit after a quiet period is slower)

| Deliverable | Where |
|---|---|
| Report and supplement | [docs/report/](docs/report/) |
| Slides | [docs/slides/](docs/slides/) |
| Demo video (YouTube) | *Link added after upload* · script in [docs/video/script.md](docs/video/script.md) |
| CRISP-DM documents | [docs/crisp-dm/](docs/crisp-dm/) |
| Decisions and parameters | [docs/decisions.md](docs/decisions.md), [docs/why_these_parameters.md](docs/why_these_parameters.md) |
| Containers and cloud | [infra/](infra/README.md), run records in [docs/cloud/](docs/cloud/) |

## Where each requirement is met

| Requirement | Where |
|---|---|
| Public repository with a detailed README | This page |
| CRISP-DM artifacts | [docs/crisp-dm/](docs/crisp-dm/): business, data understanding, data preparation, modeling, evaluation, deployment |
| Proper split and augmentation | [Data preparation](docs/crisp-dm/03_data_preparation.md); split files in `data/splits/` |
| "Why these parameters?" | [docs/why_these_parameters.md](docs/why_these_parameters.md), [docs/decisions.md](docs/decisions.md), shown on the app's About page |
| Runnable retrain and inference | [Train](#train), [Retrain](#retrain), [Predict from the command line](#predict-from-the-command-line) |
| Production website that does inference | [Live app](https://freshness-web-500935390613.us-west1.run.app) and [Run the web app](#run-the-web-app) |
| Cloud pipeline for training and evaluation | [infra/](infra/README.md); records and screenshots in [docs/cloud/](docs/cloud/) |
| Evaluation dashboards (TensorBoard) | [TensorBoard logs](#tensorboard) in `docs/tensorboard/`; screenshots [scalars](docs/screenshots/tensorboard_scalars.png) and [evaluation figures](docs/screenshots/tensorboard_eval.png) |
| Visualization of model metrics | The app's Results page; 17 figures in [reports/figures/](reports/figures/); numbers in `reports/metrics.json` |
| Report, supplement, slides | [docs/report/](docs/report/), [docs/slides/presentation.pptx](docs/slides/presentation.pptx) |

## Main finding so far

How good the model looks depends on how it is tested:

| Test | Freshness macro-F1 |
|---|---|
| Random file split (leaky; validation) | 0.995 |
| Photos of one capture session kept together (test) | 0.713 |
| Another dataset, FruQ-DB, same produce types (mean of 3 seeds) | 0.411 |

The dataset ships with augmented copies and burst photos, so a random split lets the model see near-copies of the images it is tested on. The model also does not transfer well to another source of photos. It should not be relied on for real food-safety decisions.

![Ablation scores](reports/figures/ablations.png)

![The Predict page](docs/screenshots/predict.png)

*Photo: AgriFreshNET, CC BY 4.0.*

## How it fits together

![Pipeline](docs/report/images/pipeline.png)

| Folder | Contents |
|---|---|
| `src/freshml/` | Data, models, training, evaluation, Grad-CAM, inference, packaging |
| `api/`, `web/` | FastAPI server and React pages |
| `configs/` | One file per experiment |
| `data/splits/` | Committed split files |
| `reports/` | Metrics, predictions and figures written by the code |
| `infra/` | Dockerfiles, cloud job and scripts |
| `tests/` | Tests that run without data or weights |

## Quick start

```bash
git clone https://github.com/ChanghyunKim-sjsu/fresh-produce-ml && cd fresh-produce-ml
python3.11 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
mkdir -p models && curl -L https://github.com/ChanghyunKim-sjsu/fresh-produce-ml/releases/download/v1/freshness-model-v1.tar.gz | tar -xz -C models
python -m freshml.inference photo.jpg --model models/v1     # any photo of one of the eight supported produce types
```

The web app, retraining and the cloud job are described below.

## Setup

Requires Python 3.11. The web pages also need Node.js (developed with 23).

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

### TensorBoard

The logs of every run (training curves, and the evaluation figures) are kept in [docs/tensorboard/](docs/tensorboard/), so a fresh clone can open them without training:

```bash
tensorboard --logdir docs/tensorboard    # then open http://localhost:6006
```

![TensorBoard training curves](docs/screenshots/tensorboard_scalars.png)

## Inputs, outputs and metrics

**Input:** one photo of one fruit or vegetable. Supported: banana, bittermelon, cucumber, eggplant, orange, papaya, pineapple, tomato.

**Output:** produce type; freshness stage (fresh, semi-fresh, rotten) with confidence, or "uncertain"; typical days since harvest and estimated days left; Grad-CAM heatmap.

| Metric | Meaning |
|---|---|
| Macro-F1 | Average of the F1 scores of the three stages; each stage counts equally. Main score. |
| ECE | How far confidence is from the actual share of correct answers; 0 is perfect |
| Coverage | Share of photos the app answers instead of saying "uncertain" |
| ROC-AUC, PR-AUC | How well a stage's probability ranks it above the other stages |

## Run the web app

Weights are not stored in the repository, but the model the live app serves is attached to the [v1 release](https://github.com/ChanghyunKim-sjsu/fresh-produce-ml/releases/tag/v1). To skip training:

```bash
curl -L -o freshness-model-v1.tar.gz https://github.com/ChanghyunKim-sjsu/fresh-produce-ml/releases/download/v1/freshness-model-v1.tar.gz
tar -xzf freshness-model-v1.tar.gz -C models     # creates models/v1/ (create models/ first if needed)
cd web && npm ci && npm run build && cd ..
uvicorn api.main:create_app --factory --port 8000  # open http://localhost:8000
```

To use your own training run instead, package it, build the pages and start the server:

```bash
python -m freshml.registry runs/mobilenetv3 --version v1   # writes models/v1/
cd web && npm ci && npm run build && cd ..
uvicorn api.main:create_app --factory --port 8000          # open http://localhost:8000
```

| Page | What it shows |
|---|---|
| Predict | Upload a photo: stage and confidence, produce type, shelf life, Grad-CAM, or "uncertain" |
| Results | Five tabs (Overview, Stages & produce, Uncertainty, Models & tuning, Figures). Each starts with a short answer in plain words; the technical numbers are behind "details" buttons |
| About | Short version, limits, then folded groups: how it was built, data credits and [why these parameters](docs/why_these_parameters.md) |

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Form field `file`: JPEG, PNG or WebP up to 10 MB (HEIC is not supported). Photos are not stored. |
| `GET /metrics` | Evaluation results from `reports/` |
| `GET /models` | Model packages; marks the one being served |
| `GET /health` | Status and served version |

Interactive API documentation is at `/docs`. The server reads `MODELS_DIR`, `MODEL_VERSION` (default: newest package), `REPORTS_DIR` and `WEB_DIR` from the environment.

While changing the pages, run the server and `npm run dev` in `web/` side by side.

### Predict from the command line

```bash
python -m freshml.inference photo.jpg --model models/v1 --gradcam heat.jpg
```

## Retrain

```bash
python -m freshml.train configs/mobilenetv3.yaml --run-dir runs/retrain
python -m freshml.registry runs/retrain --version v2
```

Restart the server and it serves the newest package. For the same job in a container or on Google Cloud, see [infra/](infra/README.md).

Temperature and the "uncertain" threshold are fitted on validation during packaging, so they always match the weights. There is no public retraining endpoint, on purpose.

## Hyperparameter check and documents

```bash
for f in configs/tuning/*.yaml; do python -m freshml.train "$f"; done
python -m freshml.ablations --study tuning
pip install -e ".[docs]"
python docs/report/build_report.py
python docs/report/build_supplement.py
python docs/slides/build_slides.py
```

Changing learning rate, weight decay, dropout, batch size or class weighting one at a time moved validation macro-F1 by at most 0.027, which is within the noise ([details](docs/crisp-dm/04_modeling.md)).

## Data

Images are not stored in this repository.

- **AgriFreshNET Freshness and Shelf-Life Image Dataset** — Fouzia Risdin, Hafsha Salauddin, Tasniya Aziza Tufa, Md Jakir Hossain. Mendeley Data, v1. DOI: [10.17632/42m5tb7yv9.1](https://data.mendeley.com/datasets/42m5tb7yv9/1). License: CC BY 4.0.
- **FruQ-DB** (cross-dataset test only) — [Zenodo record 7224690](https://zenodo.org/records/7224690). License: CC BY 4.0 (Abayomi-Alli and Damaševičius). The cross-dataset test uses `FruQ-multi.zip`.

## Use of AI tools

The course permits AI tools. The code, the experiments and the drafts of the report and slides were produced with an AI assistant (Claude, Anthropic) working under the author's direction; the author chose the project, made the decisions recorded in [docs/decisions.md](docs/decisions.md), and reviewed the results.

## License

Code: [MIT](LICENSE). The datasets keep their own CC BY 4.0 licenses (see Data above).
