# 2. Data Understanding

**Status:** first pass done (2026-12-02). Preparation choices confirmed (decisions #11 to #15).

Reproduce:
```bash
python -m freshml.manifest "data/raw/agrifreshnet/extracted/Processed Data" data/processed/manifest.csv
python -m freshml.eda data/processed/manifest.csv reports
```

## Source
AgriFreshNET v1, `Processed Data.zip` (347,828,971 bytes), SHA-256
`6607a48bf2817f9dfc8d4a1c32ce663c1d8308b4b1251e9bf65f074fcac53f11` (matches the value Mendeley publishes).
The public file list on 2026-12-02 held only this file; no `Raw Data.zip`.

## Findings
1. **14,160 files**, not 14,500. All are 512x512 RGB and readable.
2. **24 classes = 8 produce types x 3 freshness stages:** banana, bittermelon, cucumber, eggplant, orange, papaya, pineapple, tomato. Every class folder has exactly 590 files.
3. **The data is already augmented.** Only 5,217 files are original photos; 8,943 are copies named `aug_<n>_<original>` (mostly brightness and colour changes in the samples viewed). Originals per class range from 47 to 590.
4. **A random file split leaks.** In a 70/15/15 split by file, 82.6% of test files share a source photo with train.
5. **Photos come in bursts.** 4,286 originals have a capture time in the name. The median gap between shots in a class is 7 s; a 60 s gap rule gives 293 sessions.
6. **Perceptual hashing is not enough for grouping.** The plain backgrounds make different objects look alike to pHash (for example, two different tomatoes at distance 2 to 6).
7. **Label conflicts:** 17 images appear byte-for-byte in both Fresh Orange and Semi-fresh Orange.
8. **The day range is part of the folder name**, so it is fixed by (produce, freshness).
9. **The day range reads as days since harvest, not days remaining.** It rises with decay (tomato: fresh 1-10, semi-fresh 10-24, rotten 24-35). This is our reading of the numbers; the dataset page says "approximate post-harvest shelf-life annotation".
10. **Backgrounds are uniform.** The samples viewed (6 per class) were almost all on white or pale cloth, although the dataset page describes markets, farms and storage sites.

![Original and augmented files per class](../../reports/figures/class_composition.png)

## What this means
- Drop the shipped augmented copies and augment during training.
- Split by capture session, not by file.
- No learned shelf-life head: use a lookup table on the predicted (produce, freshness).
- Expect a drop on photos with other backgrounds; test for it (FruQ-DB, own photos).
- Freshness stages are fairly balanced (1,934 / 1,660 / 1,623 originals), but some produce-stage cells are small.
