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
