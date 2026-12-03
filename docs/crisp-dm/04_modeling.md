# 4. Modeling

**Status:** baseline trained (2026-12-02). Pretrained backbones and ablations not started.

```bash
python -m freshml.train configs/baseline.yaml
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
