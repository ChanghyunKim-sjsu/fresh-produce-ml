# PROJECT_PLAN.md — Fresh Produce Freshness & Shelf-Life Classifier

**Author:** Changhyun Kim (solo)
**Course:** Final project — end-to-end AI/ML data mining full-stack application
**Methodology:** CRISP-DM
**Timeline:** ASAP (target ~7–8 days)
**Last revised:** 2026-12-02 (scope trimmed, see `docs/decisions.md`)

---

## 1. Problem Statement
Classify the freshness stage of fruits and vegetables (Fresh / Semi-Fresh / Rotten) from a smartphone photo, and estimate the remaining shelf-life range. Deliver this as a production web app where users upload a photo and get a prediction with an explanation (Grad-CAM). The app must also support retraining.

- **Input:** RGB image of a single fruit or vegetable (JPG/PNG)
- **Output:** produce type, freshness stage + confidence, shelf-life range, Grad-CAM heatmap
- **Low-confidence handling:** return "uncertain" when max confidence is below a threshold

### Central question (the story of the report and video)
**Does a score measured on a cleanly split test set hold up under real-world conditions?**
Leakage-free split → cross-dataset test (FruQ-DB) and own photos → failure analysis.

---

## 2. Rubric Checklist (must cover all)
- [ ] Public GitHub repo, accessible without login, containing ALL artifacts
- [ ] README.md with full details
- [ ] Presentation deck (PowerPoint)
- [ ] 5–15 min demo video (purpose, alternatives/ablations, tuning, deployment, working demo, CRISP-DM usage)
- [ ] CRISP-DM artifacts, with the methodology stated clearly
- [ ] Runnable app on GitHub (not just Colab): **retrain + infer**
- [ ] Production website doing inference
- [ ] Cloud production pipeline showing model training + eval
- [ ] Eval dashboards (TensorBoard) + model evaluation & metrics
- [ ] **20% of the project = visualization of model metrics** (very important)
- [ ] Proper dataset split and data augmentation
- [ ] Heavily documented app, including a **"Why these parameters?"** section (loss, activation, normalization, augmentation, optimizer, etc.)
- [ ] Inputs, outputs, and key metrics explained
- [ ] Written from scratch: Turnitin is used, so no copy-pasting public notebooks

### Report structure & weights
| Section | Weight |
|---|---|
| Title, Author, Abstract (≤300 words) | – |
| Introduction | 10% |
| Related Work | 10% |
| Data | 10% |
| Methods (incl. alternatives considered) | 30% |
| Experiments & Results (ablations, tuning, visualizations, failure modes) | 30% |
| Conclusion | 5% |
| Writing / Formatting | 5% |
| Supplementary material (separate file) | – |

---

## 3. Data

### Primary: AgriFreshNET Freshness and Shelf-Life Image Dataset
- Source: Mendeley Data, v1, published 2026-07-30
- DOI: 10.17632/42m5tb7yv9.1
- URL: https://data.mendeley.com/datasets/42m5tb7yv9/1
- Authors: Fouzia Risdin, Hafsha Salauddin, Tasniya Aziza Tufa, Md Jakir Hossain (East West University)
- License: **CC BY 4.0** (attribution required)
- ~14,500 RGB images, 24 classes of fruits & vegetables
- Freshness labels: Fresh / Semi-Fresh / Rotten
- Shelf-life annotation per sample (ranges such as 1–4, 4–7, 8–12, 24–35 days, depending on produce)
- Real-world smartphone photos (markets, supermarkets, households, farms, storage)
- Files: `Raw Data.zip`, `Processed_Data.zip`

**To verify during EDA (open questions):**
- [ ] The class list and per-class counts (not listed on the dataset page)
- [ ] The total count mismatch: "~14,500 images" vs "avg 569/class × 24 ≈ 13,656"
- [ ] Do the "24 classes" mean produce types, or produce × freshness?
- [ ] The file format and field names of the shelf-life annotation
- [ ] **Is shelf-life fully determined by (produce type, freshness)?** (decides the head design)
- [ ] Do shelf-life ranges differ or overlap across produce types?
- [ ] Near-duplicate images (leakage risk across splits)

### Secondary (cross-dataset generalization test): FruQ-DB
- Source: Zenodo record 7224690 — https://zenodo.org/records/7224690
- 5,647 images (224×224), 11 fruit types, frames taken from time-lapse videos
- Labels: Fresh / Mild / Rotten → map Mild ≈ Semi-Fresh
- Test only. Label definitions and produce types may not match, so interpret with care.
- [ ] Verify license before use

### Extra: own smartphone photos
A small real-world test set of my own photos, used for a "real-use" performance report. Include a few non-produce photos to check the "uncertain" output.

---

## 4. Methodology: CRISP-DM (artifacts in `docs/crisp-dm/`)
1. **Business Understanding:** problem, users, success criteria (macro-F1 target, latency target)
2. **Data Understanding:** EDA, class distribution, image size stats, duplicate check, label sanity
3. **Data Preparation:** duplicate grouping **before** splitting, then stratified group split (70/15/15, fixed seed), resizing, normalization (ImageNet mean/std), augmentation pipeline
4. **Modeling:** baseline CNN → transfer-learning backbones → shelf-life design decided after EDA
5. **Evaluation:** metrics, visualizations, ablations, cross-dataset test, failure modes
6. **Deployment:** API + web app + Docker + cloud training/inference pipeline

---

## 5. Modeling Plan
- **Framework:** PyTorch + `timm` (pretrained backbones) + TensorBoard
- **Baseline:** small CNN trained from scratch
- **Backbones to compare:** MobileNetV3-Large, EfficientNet-B0 (ConvNeXt-Tiny only if time allows)
- **Heads:** freshness classification, produce type, shelf-life. If shelf-life turns out to be determined by (type, freshness), use a lookup table instead of a learned head.

### Ablation / experiment matrix
Change **one factor at a time** from a single reference configuration (not a full grid).

| Factor | Variants |
|---|---|
| Backbone | baseline CNN / MobileNetV3 / EfficientNet-B0 / (ConvNeXt-T) |
| Pretraining | ImageNet pretrained vs from scratch |
| Fine-tuning | frozen backbone vs full fine-tune |
| Augmentation | none / basic (flip, crop, color jitter) / strong (RandAugment) |
| Loss | cross-entropy / label smoothing / class-weighted (if imbalanced) |
| Image size | 160 vs 224 |
| Task setup | single-task vs multi-task |
| Deployment (low priority) | PyTorch vs ONNX (latency/size) |

### Hyperparameter tuning
Learning rate, batch size, weight decay, epochs with early stopping. Small grid.

---

## 6. Evaluation & Visualization (20% of grade — make it rich)
**Single source of truth:** evaluation code writes `metrics.json` and figures. The web app, README, report, and slides all read from them.

- Accuracy, **macro-F1** (primary), per-class precision/recall/F1
- Confusion matrix (normalized)
- One-vs-rest ROC-AUC and PR-AUC curves
- Calibration: reliability diagram + ECE
- Confidence threshold vs accuracy/coverage curve (for the "uncertain" output)
- Shelf-life: metrics depend on the EDA result. Prefer error in days (range midpoint) if bins differ across produce.
- Training curves (loss/acc/F1) in TensorBoard
- Ablation comparison table + bar charts
- Grad-CAM samples (correct vs incorrect predictions)
- t-SNE/UMAP of embeddings
- Cross-dataset (FruQ-DB) performance drop analysis
- Failure-mode gallery (lighting, background, Semi-Fresh confusion)
- Inference latency & model size per backbone

---

## 7. Application
- **Backend:** FastAPI
  - `POST /predict` — image → type, freshness, shelf-life, confidence, Grad-CAM
  - `GET /metrics` — serves the latest eval results
  - `GET /models` — lists model versions
- **Retraining:** CLI command, run locally or as a Cloud Run Job. No public retrain endpoint (anyone could trigger paid compute). If an endpoint is needed, it requires a token and only triggers the job.
- **Frontend:** React (Vite), 3 pages
  - **Predict:** upload, result, Grad-CAM overlay
  - **Results:** metrics dashboard and ablations
  - **About:** data, CRISP-DM, "Why these parameters?"
- **Packaging:** one Docker container (FastAPI serves the built React app)

---

## 8. Cloud Pipeline — Google Cloud Platform
- **Local (Mac, MPS):** full experiments & ablations
- **Cloud Run Job (CPU):** containerized retrain (frozen backbone, head fine-tune) + evaluation → writes TensorBoard logs, metrics JSON, and model artifacts to Cloud Storage
- **Cloud Storage:** dataset copy, model registry (versioned folders), TensorBoard logs
- **Artifact Registry + Cloud Build:** build & store Docker images
- **Cloud Run Service:** one service for the web app and inference
- Screenshots/logs of cloud runs → `docs/cloud/`

---

## 9. Repository Structure
```
fresh-produce-ml/
├── README.md
├── PROJECT_PLAN.md
├── pyproject.toml
├── configs/                 # YAML experiment configs
├── data/                    # raw/ and processed/ gitignored; splits/ committed
├── notebooks/
│   └── 01_eda.ipynb
├── src/freshml/
│   ├── data.py              # dataset, splits
│   ├── transforms.py        # augmentation pipelines
│   ├── models.py            # backbones + heads
│   ├── train.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── export.py            # ONNX
├── runs/                    # TensorBoard logs (gitignored, export key plots)
├── reports/figures/         # saved metric plots
├── api/                     # FastAPI app
├── web/                     # React (Vite) app
├── infra/                   # Dockerfile, cloud configs
├── docs/
│   ├── decisions.md         # what we chose, why, alternatives
│   ├── crisp-dm/            # 01_business ... 06_deployment
│   ├── report/              # final paper
│   ├── slides/              # presentation deck
│   ├── video/               # demo video link
│   └── cloud/               # cloud run screenshots/logs
└── tests/
```

---

## 10. Schedule (fast track)
| Day | Tasks |
|---|---|
| 1 | Repo skeleton, EDA, resolve open data questions, group split |
| 2–3 | Baseline + backbones, ablations, TensorBoard logging |
| 4 | Evaluation: confusion matrix, PR/ROC, calibration, Grad-CAM, FruQ-DB cross-test, failure modes |
| 5 | FastAPI + React app |
| 6 | Docker + cloud training job + deployment |
| 7–8 | README, CRISP-DM docs, report, slides, demo video |

---

## 11. Rules for Myself
- Write all code from scratch; use libraries (PyTorch, timm, scikit-learn), not copied notebooks
- Fix random seeds; log every experiment config
- Never touch the test set during tuning
- Log every design decision in `docs/decisions.md`
- Cite AgriFreshNET (CC BY 4.0) and FruQ-DB in README and report
