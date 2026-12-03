# 3. Data Preparation

**Status:** split built (2026-12-02).

```bash
python -m freshml.split data/processed/manifest.csv data/splits
```

## Cleaning
| Step | Files |
|---|---|
| Original photos | 5,217 |
| Removed: same image under two labels | 34 |
| Removed: byte-identical repeats | 9 |
| **Kept** | **5,174** |

## Capture-session groups
Photos of one produce type are put in one group when they were taken less than 30 minutes apart (any freshness label), share a date and one of them has no capture time, belong to one numbered file name series, or have the same perceptual hash. Result: 234 groups, the largest with 127 photos.

## Session split (`data/splits/session.csv`, seed 42)
| Split | Photos | Share |
|---|---|---|
| train | 3,383 | 65% |
| val | 910 | 18% |
| test | 881 | 17% |

Whole groups are assigned, so the shares are not exactly 70/15/15. Checked: no group, identical file, or identical perceptual hash (within a produce type) appears in two splits.

`data/splits/random.csv` is the leaky comparison: all 14,160 files split at random by file.

## Known limits
- Many classes have only **one or two sessions** in val or test, so per-class scores are noisy. Overall scores are more reliable than per-class ones.
- Grouping uses time and file names. The same physical item photographed on **different days** can still be in two splits, so some leakage may remain.

## Preprocessing and augmentation
- Resize to 224x224; normalise with ImageNet mean and standard deviation.
- Train only (`basic`): random resized crop (70-100% of area), horizontal and vertical flip, brightness and contrast 0.2, saturation 0.1.
- No hue shift: colour is a freshness cue.
