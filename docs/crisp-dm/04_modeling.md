# 4. Modeling

**Status:** baseline and two pretrained backbones trained (2026-12-02). Ablations and tuning not started.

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
