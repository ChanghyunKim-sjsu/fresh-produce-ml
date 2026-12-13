# 5. Evaluation

**Status:** test split, calibration, Grad-CAM, embeddings, latency and cross-dataset test done (2026-12-03). Own photos and non-produce photos not tested yet.

```bash
python -m freshml.evaluate runs/mobilenetv3 runs/mobilenetv3_seed1 runs/mobilenetv3_seed2 --test
python -m freshml.plots
python -m freshml.gallery runs/mobilenetv3 --split test
python -m freshml.benchmark
python -m freshml.crossdataset runs/mobilenetv3 runs/mobilenetv3_seed1 runs/mobilenetv3_seed2
tensorboard --logdir runs      # training curves, and evaluation figures under runs/eval
```

All numbers come from [`reports/metrics.json`](../../reports/metrics.json).

## Protocol
Written down before the test split was read (decisions #25 to #29): the recipe is the reference model; seed 42 is the primary model; temperature and the "uncertain" threshold are fitted on validation; the test split is evaluated for this fixed recipe only.

## Headline
| | Validation | Test |
|---|---|---|
| Images | 910 | 881 |
| Freshness macro-F1, primary seed | 0.711 | **0.713** |
| 95% interval over capture sessions | 0.570 to 0.821 | 0.594 to 0.813 |
| Freshness macro-F1, three seeds | 0.711 / 0.697 / 0.706 (mean 0.705) | 0.713 / 0.766 / 0.717 (mean 0.732) |
| Freshness accuracy, primary seed | 0.719 | 0.728 |
| Always guessing the largest class | 0.384 | 0.389 |

![Seeds and intervals](../../reports/figures/seeds.png)

The interval is wide because photos come in a limited number of sessions (31 in test). Differences of a few hundredths between models cannot be resolved with this data.

## Freshness, test split
| Stage | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Fresh | 0.850 | 0.776 | 0.811 | 0.935 | 0.889 |
| Semi-fresh | 0.675 | 0.477 | 0.559 | 0.769 | 0.696 |
| Rotten | 0.652 | 0.941 | 0.770 | 0.943 | 0.844 |

![Confusion matrix](../../reports/figures/confusion_freshness.png)
![ROC and precision-recall](../../reports/figures/roc_pr.png)

- Semi-fresh is the weak class: 101 of 283 semi-fresh images were called rotten and 47 fresh.
- The model leans to "rotten": it finds 94% of rotten images but only 65% of its "rotten" answers are right.
- No rotten image was called fresh; 27 of 343 fresh images were called rotten.

## By produce type, test split
![Per produce](../../reports/figures/per_produce.png)
![Produce confusion](../../reports/figures/confusion_produce.png)

Produce type is almost always right (macro-F1 0.996). Freshness varies widely: bittermelon 0.96 accuracy, cucumber 0.40 and pineapple 0.41. Each produce-stage cell has very few sessions, so these per-type numbers are noisy.

The shelf-life lookup is correct (produce and stage both right) for 72.8% of test images.

## Calibration and the "uncertain" output
| | Validation | Test |
|---|---|---|
| ECE before scaling | 0.152 | 0.141 |
| ECE after temperature scaling (T = 2.98) | 0.092 | 0.070 |
| Share answered at threshold 0.57 | 68% | 66% |
| Accuracy of answers | 80.2% | 85.0% |

![Reliability](../../reports/figures/reliability.png)
![Coverage and accuracy](../../reports/figures/coverage.png)

Limits: on validation, raising the threshold further does not raise accuracy much above 0.83, so some mistakes are made with high confidence. The threshold was not tested on photos of things that are not produce.

## What the model looks at
![Embeddings](../../reports/figures/tsne.png)

The t-SNE plot is drawn from the test split. Images separate mainly by produce type. Within a type, the stages come apart for some (banana, bittermelon) and overlap for others (eggplant). t-SNE distances are only a qualitative guide.

![Correct predictions](../../reports/figures/gradcam_correct.png)
![Failures](../../reports/figures/gradcam_failures.png)

In the examples shown, the Grad-CAM heat sits on the produce, not on the cloth. This is a visual check of a few images, not a proof that the background is ignored. The dataset has no lighting or background labels, so we cannot measure their effect.

## Speed and size
Single image on the M3 CPU with 2 threads (not yet measured on the cloud service).

| Model | Median latency | Weights |
|---|---|---|
| Small CNN | 8.1 ms | 3.9 MB |
| MobileNetV3-Large | 34.0 ms | 17.1 MB |
| EfficientNet-B0 | 69.5 ms | 16.4 MB |

![Latency and size](../../reports/figures/benchmark.png)

## Cross-dataset test: FruQ-DB
The trained models were applied unchanged to FruQ-DB ([Zenodo 7224690](https://zenodo.org/records/7224690), Abayomi-Alli and Damaševičius, CC BY 4.0), using the four produce types both datasets share: banana, cucumber, papaya, tomato (4,106 frames from `FruQ-multi.zip`, MD5 checked). "Mild" is read as semi-fresh. Temperature and threshold are the ones from our validation split. FruQ images are not stored in this repository.

Preprocessing was fixed before scoring: the 1280x720 frames are padded to a square (decision #30). Squashing them instead is reported as a check.

| Same four produce types | Our test split | FruQ-DB |
|---|---|---|
| Images | 457 | 4,106 |
| Freshness macro-F1, primary seed | 0.706 | **0.500** |
| Freshness macro-F1, three seeds | – | 0.500 / 0.369 / 0.362 (mean 0.411) |
| Same, frames squashed instead | – | 0.489 / 0.344 / 0.415 |
| Freshness accuracy, primary seed | 0.742 | 0.621 (largest class: 0.442) |

![Cross-dataset comparison](../../reports/figures/fruq_comparison.png)
![FruQ-DB confusion](../../reports/figures/fruq_confusion.png)

- **The score drops sharply.** The primary seed is the best of the three here, so the mean (0.411) is the fairer figure.
- **Semi-fresh almost disappears:** recall 0.031; 85% of "mild" frames are called fresh.
- **Produce type also fails:** FruQ papaya is never recognised (mostly read as cucumber), and banana is recognised 33% of the time (mostly read as pineapple). Produce accuracy over all frames is 0.625.
- **"Uncertain" does not protect against this.** Only 25% of frames pass the threshold, and those answers are 51% accurate, far from the 80% target.

Likely reasons, which this experiment does not separate: other varieties (for example yellow papaya and long cucumbers), several tomatoes or a cut tomato in one frame, bright studio backgrounds, and a different meaning of "mild" (in the frames viewed, some look nearly fresh).

Caution: FruQ frames come from time-lapse videos, so 4,106 frames show very few separate objects. Read these numbers as a warning about transfer, not as a precise estimate.

## Answer to the central question
Does the clean test score hold up under other conditions? **No.** Macro-F1 goes from 0.995 (random file split, validation) to about 0.71 (session split) to about 0.41 to 0.50 (another dataset). The three are measured on different data, so they show direction and size, not a like-for-like difference.

## Not done
- A labelled set of the author's own smartphone photos, and a systematic test of non-produce objects. Informal checks only (2026-12-12): the live page uploads and shows a result from a phone browser, and one photo of a drink bottle (4284 x 5712 pixels) gave "uncertain" with the three stages at 33, 34 and 33 percent. One example does not show that other objects are rejected.
- Failure analysis by lighting or background (no labels for either).
