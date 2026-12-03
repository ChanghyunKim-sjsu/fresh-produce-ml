# 4. Modeling

**Status:** backbone comparison, eight ablations and a one-at-a-time hyperparameter check done (2026-12-03).

```bash
python -m freshml.train configs/baseline.yaml
python -m freshml.train configs/mobilenetv3.yaml
python -m freshml.train configs/efficientnet_b0.yaml
python -m freshml.compare baseline mobilenetv3 efficientnet_b0
tensorboard --logdir runs
```

## Setup
Two heads (freshness, produce) on a shared backbone; cross-entropy on each, equal weight. AdamW, one-cycle schedule, early stopping on validation freshness macro-F1.

## Baseline: small CNN from scratch
Saved in [`reports/metrics/baseline/`](../../reports/metrics/baseline/). **Validation split only; the test split has not been used.**

| Metric (val, best epoch 17 of 27) | Value |
|---|---|
| Freshness macro-F1 | 0.590 |
| Freshness accuracy | 0.609 (always guessing "fresh": 0.384) |
| Recall: fresh / semi-fresh / rotten | 0.765 / 0.388 / 0.633 |
| Produce macro-F1 | 0.844 |
| Shelf-life lookup accuracy | 0.563 |
| Training time (Apple M3) | about 16 minutes |

Observations
- Semi-fresh is the hardest stage: 101 of 278 semi-fresh images were called fresh.
- 67 of 349 fresh images were called rotten, two stages away.
- Cucumber has the lowest produce recall (0.434).
- Validation F1 swings between epochs (0.46 to 0.57 over the last five), and train F1 (0.79) is well above validation. The best-epoch value is therefore somewhat optimistic.
- One seed only.

## Backbone comparison (validation split only)

| Model | Params (M) | Freshness macro-F1 | Accuracy | Recall fresh / semi / rotten | Produce macro-F1 | Shelf-life lookup | Best epoch |
|---|---|---|---|---|---|---|---|
| Small CNN (scratch) | 0.98 | 0.590 | 0.609 | 0.765 / 0.388 / 0.633 | 0.844 | 0.563 | 17 of 27 |
| MobileNetV3-Large | 4.22 | 0.711 | 0.719 | 0.782 / 0.576 / 0.781 | 0.970 | 0.714 | 3 of 11 |
| EfficientNet-B0 | 4.02 | 0.710 | 0.718 | 0.814 / 0.568 / 0.746 | 0.957 | 0.712 | 10 of 18 |

![Scores and learning curves](../../reports/figures/backbones.png)

**Settings that differ:** the pretrained models use learning rate 0.0003 and batch size 32; the baseline uses 0.003 and 64. This compares whole recipes. It does not isolate the effect of pretraining; that needs its own ablation on one backbone.

Observations
- Both pretrained models reach about 0.71, against 0.59 for the baseline.
- MobileNetV3-Large and EfficientNet-B0 are **tied**: they differ by 0.001, while each model's validation F1 moves by about 0.05 between epochs. One seed each.
- Most of the gain is on semi-fresh and rotten recall. Semi-fresh is still the weakest stage.
- Both overfit: train F1 at the best epoch was 0.90 (MobileNetV3) and 0.98 (EfficientNet-B0).
- Training cost in a synthetic-input test on the M3 at batch 32: MobileNetV3 117 images/s with 2.4 GB GPU memory; EfficientNet-B0 64 images/s with 4.6 GB. This is not inference latency.

## Ablations (validation split only)

Reference: MobileNetV3-Large, ImageNet pretrained, full fine-tuning, basic augmentation, 224 px, cross-entropy, two heads. Configs: `configs/ablation/`.

```bash
for f in configs/ablation/*.yaml; do python -m freshml.train "$f"; done
python -m freshml.ablations
```

| Variant | Freshness macro-F1 | Change | Recall fresh / semi / rotten | Produce macro-F1 | Best epoch | Minutes |
|---|---|---|---|---|---|---|
| Reference (pretrained, basic aug, 224 px) | 0.711 | – | 0.782 / 0.576 / 0.781 | 0.970 | 3 of 11 | 7.6 |
| No augmentation | 0.724 | +0.013 | 0.831 / 0.586 / 0.756 | 0.948 | 3 of 11 | 6.4 |
| 160 px input | 0.719 | +0.008 | 0.874 / 0.550 / 0.731 | 0.905 | 4 of 12 | 4.2 |
| Single task (freshness only) | 0.709 | -0.002 | 0.782 / 0.579 / 0.770 | n/a | 3 of 11 | 6.4 |
| Label smoothing 0.1 | 0.702 | -0.009 | 0.782 / 0.597 / 0.714 | 0.965 | 4 of 12 | 7.4 |
| Strong augmentation (RandAugment) | 0.701 | -0.010 | 0.825 / 0.547 / 0.728 | 0.971 | 11 of 19 | 11.9 |
| Frozen backbone * | 0.675 | -0.036 | 0.713 / 0.590 / 0.721 | 0.994 | 6 of 14 | 2.1 |
| No pretraining * | 0.612 | -0.099 | 0.613 / 0.576 / 0.650 | 0.809 | 21 of 31 | 42.2 |
| Random file split (leaky) | 0.995 | +0.284 | 0.999 / 0.990 / 0.996 | 1.000 | 26 of 30 | 50.1 |

\* Learning rate 0.003 instead of 0.0003 (the scratch run also had 40 epochs and patience 10).

![Ablation scores](../../reports/figures/ablations.png)

### What we can and cannot say
- **Leakage inflates the score a lot.** A random file split scores 0.995; the session split scores 0.711. The two are measured on different validation sets, and the random split changes two things at once (augmented copies included, no session grouping), so we cannot say how much each contributes.
- **Pretraining helps:** without it the score drops to 0.612 (-0.099), more than the epoch-to-epoch noise of about 0.05. One seed, and the learning rate differs.
- **No clear effect** for augmentation (none or strong), 160 px input, label smoothing, or single task: all within 0.013 of the reference.
- **Frozen backbone** is lower (-0.036), which is still within the noise.
- Each score is the best epoch of one seed, so every number is somewhat optimistic.

## Hyperparameter check (validation split only)

Same reference. One setting changes per run, one seed each. Configs: `configs/tuning/`.

```bash
for f in configs/tuning/*.yaml; do python -m freshml.train "$f"; done
python -m freshml.ablations --study tuning
```

| Variant | Freshness macro-F1 | Change | Recall fresh / semi / rotten | Produce macro-F1 | Best epoch | Minutes |
|---|---|---|---|---|---|---|
| Reference (lr 0.0003, wd 0.01, dropout 0.2, batch 32) | 0.711 | – | 0.782 / 0.576 / 0.781 | 0.970 | 3 of 11 | 7.6 |
| Weight decay 0.001 | 0.716 | +0.005 | 0.799 / 0.565 / 0.792 | 0.970 | 3 of 11 | 8.1 |
| Weight decay 0.05 | 0.715 | +0.004 | 0.782 / 0.572 / 0.799 | 0.971 | 3 of 11 | 8.5 |
| Batch size 16 | 0.711 | +0.000 | 0.774 / 0.590 / 0.770 | 0.963 | 6 of 14 | 11.4 |
| Dropout 0.5 | 0.710 | -0.001 | 0.817 / 0.579 / 0.735 | 0.954 | 3 of 11 | 9.9 |
| Class-weighted freshness loss | 0.706 | -0.005 | 0.777 / 0.554 / 0.795 | 0.965 | 3 of 11 | 9.2 |
| Learning rate 0.0001 | 0.706 | -0.005 | 0.774 / 0.586 / 0.749 | 0.951 | 4 of 12 | 11.1 |
| Learning rate 0.001 | 0.684 | -0.027 | 0.739 / 0.536 / 0.788 | 0.966 | 3 of 11 | 10.3 |

![Hyperparameter runs](../../reports/figures/tuning.png)

- **No setting moved the score beyond the noise.** The largest change is learning rate 0.001 (-0.027), below the epoch-to-epoch noise of about 0.05.
- Class weighting did not help: semi-fresh recall was 0.554 against 0.576. The three stages are fairly balanced to begin with.
- Weight decay 0.001 and 0.05 score slightly higher (+0.005, +0.004). That is far too small to call an improvement.
- These runs were made after the test split had been read. By a rule written beforehand ([decision 38](../decisions.md)), the served model stays the reference and the test split was not evaluated for them.
- Settings were changed one at a time, so interactions between them were not tested.

## Not run
ConvNeXt-Tiny, a full hyperparameter grid, and repeated seeds for the comparison runs (only the final recipe was repeated, see [05](05_evaluation.md)).
