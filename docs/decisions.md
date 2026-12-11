# Decision log

One entry per decision: what we chose, why, and what else we considered.
This feeds the "Why these parameters?" page and the Methods section of the report.

## 2026-12-02 — Project setup

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 1 | Central question: does the clean test score hold up in real-world conditions? | Gives the report and video one storyline | A feature list with no single question |
| 2 | Evaluation writes `metrics.json` and figures; everything else reads them | Numbers cannot drift between app, README, report, and slides | Copying numbers by hand |
| 3 | Compare a small CNN, MobileNetV3-Large, EfficientNet-B0; ConvNeXt-Tiny only if time allows | Fits the timeline and still covers scratch vs pretrained | All four backbones from the start |
| 4 | Ablations change one factor at a time from a reference config | A full grid is too many runs | Full factorial grid |
| 5 | ~~Small grid for hyperparameters~~ (replaced by #37) | Simple to run and explain | Optuna |
| 6 | ONNX export is low priority; no quantization | Limited effect on the grade | ONNX + quantized comparison |
| 7 | Retraining through a CLI and a Cloud Run Job; no public retrain endpoint | A public endpoint lets anyone spend cloud money | Open `POST /retrain` (a token-protected one stays optional) |
| 8 | Web app has 3 pages and ships as one container | Less to build, deploy, and document | 5 pages, separate api and web containers |
| 9 | ~~Group near-duplicates before splitting~~ (replaced by #12) | Prevents the same object from appearing in train and test | Plain stratified random split |
| 10 | Commit split files in `data/splits/`; keep images out of git | Anyone can reproduce the exact split | Gitignore all of `data/` |

## 2026-12-02 — After EDA
Findings: [crisp-dm/02_data_understanding.md](crisp-dm/02_data_understanding.md)

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 11 | Use only the original photos; augment during training | The shipped copies leak across splits and hide the augmentation we want to study | Use all 14,160 files |
| 12 | Split by capture session | Burst shots of one object must stay together; pHash confuses different objects on plain cloth | pHash grouping, random file split |
| 13 | Remove images that carry two labels | The correct label is unknown | Keep one of the two labels |
| 14 | Shelf-life from a lookup table on (produce, freshness); days remaining shown as an estimate = first rotten day minus the current range | The day range is fixed per class, so a learned head adds nothing | Multi-task shelf-life head |
| 15 | Add an experiment: random file split vs session split | Measures how much leakage inflates the score | Report the session split only |

## 2026-12-02 — Split and baseline

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 16 | Session = same produce, less than 30 minutes apart | Also groups an object re-shot a few minutes later; few gaps fall between 5 minutes and several hours | 60 s gap, one group per day |
| 17 | Two heads (freshness, produce), losses added with equal weight | The shelf-life lookup needs both | One 24-class head; freshness only |
| 18 | No hue augmentation, mild saturation | Colour signals freshness | Standard strong colour jitter |
| 19 | Baseline: 5 conv blocks, AdamW, one-cycle schedule, early stopping on val freshness macro-F1 | Simple reference that trains in minutes | Fixed learning rate; early stopping on loss |

## 2026-12-02 — Pretrained backbones

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 20 | Pretrained models: full fine-tuning, peak learning rate 0.0003 | Ten times lower than from scratch, so pretrained weights are not overwritten quickly | Same rate as the baseline; frozen backbone (left for an ablation) |
| 21 | Batch size 32 for pretrained models | EfficientNet-B0 at 64 ran out of memory on the 16 GB Mac; both use 32 to compare fairly | Batch 64 |

## 2026-12-02 — Ablations

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 22 | Reference model for ablations: MobileNetV3-Large | Tied with EfficientNet-B0 on validation F1, faster to train, half the GPU memory | EfficientNet-B0 |
| 23 | The from-scratch and frozen-backbone variants use learning rate 0.003 (scratch also 40 epochs, patience 10) | At 0.0003 they would under-train, which would make the comparison unfair | Change only the one factor |
| 24 | Run each ablation once; repeat with 3 seeds only where a conclusion depends on it | Time limit; epoch-to-epoch noise is about 0.05, so small gaps are not meaningful | 3 seeds for everything |

## 2026-12-03 — Evaluation protocol (written before the test split was read)

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 25 | Final recipe = the reference (MobileNetV3-Large, basic augmentation, 224 px, two heads) | No ablation beats it by more than the noise | Pick the top validation score (no augmentation, +0.013) |
| 26 | Run the reference with seeds 42, 1 and 2; report test mean and spread over the three | Shows run-to-run noise without repeating every ablation | 3 seeds for every close ablation |
| 27 | Seed 42 is the model for detailed figures and deployment, fixed in advance | Avoids picking the luckiest seed | Best of three |
| 28 | Temperature and the "uncertain" threshold are fitted on validation only | The test split stays untouched by tuning | Fit on test |
| 29 | 95% intervals by resampling whole capture sessions | Photos within a session are not independent | Resampling single photos |

| 30 | Non-square photos are padded to a square (edge colour), not cropped; decided after looking at FruQ-DB frames and before scoring them | The produce spans the wide frame, so a centre crop cuts it off | Centre crop; squashing (reported as a check) |
| 31 | The "uncertain" target is 80% accuracy among answered validation images | A clear, explainable rule | Fixed threshold such as 0.5 |

## 2026-12-03 — Web app

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 32 | A model package holds weights, temperature and threshold; the two values are fitted while packaging | A retrained model can never run with another model's threshold | Read them from `reports/metrics.json` |
| 33 | Serve on CPU, one photo at a time | Matches the planned Cloud Run service; Grad-CAM hooks into the shared model | Parallel requests on one model |
| 34 | React with address-based routing and hand-written charts; libraries are only React and a Markdown renderer | Three pages and a few simple charts; easy to explain | Router and chart libraries |
| 35 | The server accepts JPEG, PNG and WebP, applies the phone rotation tag and keeps no photo | Covers common phone and desktop files without storing user data | HEIC support (not added) |
| 36 | When "uncertain", show no shelf life and no per-produce track record | There is no answer to act on, and the guessed produce type may be wrong | Show everything |

## 2026-12-03 — Hyperparameter check (written before these runs)

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 37 | Vary one setting at a time from the reference: learning rate, weight decay, dropout, batch size, class weighting; compare on validation only | Shows how sensitive the result is, within the time available | Full grid or Optuna |
| 38 | The served model stays the reference whatever these runs show; the test split is not evaluated for them | The test split was already read, so choosing a new model now and testing it would make the test score optimistic | Switch to the best configuration and test again |

## 2026-12-08 — Web app readability

| # | Decision | Why | Alternative considered |
|---|---|---|---|
| 39 | Freshness stages are green, amber and red everywhere (app, figures, slides); every other emphasis uses violet and neutral bars stay blue | Matches what people expect from similar apps. The earlier fresh = blue, rotten = green read backwards. Stage colours are used for stages only | Keep the old colours |
| 40 | Colour is never the only cue: every bar, table row, legend and verdict also carries the stage name | Red and green are hard to tell apart for some colour-blind readers | Colour alone |
| 41 | Results is split into five tabs and About folds its long tables into groups; each starts with a short answer in everyday words and keeps the technical numbers behind "details" | The pages were 4 to 5 screens of equal-weight cards; first-time readers did not know where to start | Left-hand table of contents; two-column layout |
| 42 | The Predict result puts the photo (with the heatmap slider) first, then one plain sentence, the days left, and the per-stage confidence and track record behind "details". A low track record stays visible as a warning | Same reason as 41: the answer should be readable at a glance. Honesty about weak produce types must not be hidden in a fold | Keep every number visible on one card |

## Open
- ConvNeXt-Tiny: not run
