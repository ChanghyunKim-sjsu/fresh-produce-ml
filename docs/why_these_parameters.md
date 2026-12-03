## Why these parameters?

Every choice below says whether it was **tested** (we compared it with an alternative), **reasoned** (chosen for a stated reason, not compared) or **default** (a common value we did not tune). Scores are freshness macro-F1 on the validation split, one seed each unless noted. Differences under about 0.05 are within noise.

### Problem and metric

| Choice | Basis | Why |
|---|---|---|
| Three freshness stages plus produce type | reasoned | These are the dataset's labels. Shelf life follows from both. |
| Macro-F1 as the main metric | reasoned | Each stage counts equally. Accuracy is shown beside it, with the score of always guessing the largest class. |
| Shelf life from a lookup table | reasoned | The dataset gives one day range per (produce, stage), so a learned head would add nothing. |

### Data

| Choice | Basis | Why |
|---|---|---|
| Original photos only | reasoned | The shipped augmented copies would leak across splits. |
| Split by capture session | tested | A random file split scores 0.995, the session split 0.711. The random split mostly measures memory of near-copies. |
| Input 224 × 224 | tested | 160 px scored 0.719 against 0.711: no clear difference, so the pretrained models' usual size stays. |
| Normalise with ImageNet mean and standard deviation | reasoned | The pretrained weights were learned on inputs scaled this way. |
| Pad non-square photos to a square | reasoned | A centre crop would cut off produce that spans a wide frame. |

### Augmentation (training only)

| Choice | Basis | Why |
|---|---|---|
| Random resized crop (70–100% of area), horizontal and vertical flip | reasoned | Produce has no fixed position or orientation. |
| Brightness and contrast 0.2, saturation 0.1, **no hue shift** | reasoned | Colour is how freshness shows, so it must not be altered much. |
| This "basic" recipe over none or RandAugment | tested | None 0.724, strong 0.701, basic 0.711: all within noise. Basic stays because it matches how photos vary in use; the data does not prove it is better. |

### Model

| Choice | Basis | Why |
|---|---|---|
| MobileNetV3-Large | tested | Small CNN 0.590, EfficientNet-B0 0.710, MobileNetV3 0.711. It ties with B0 and takes about half the time per image on CPU (34 ms against 70 ms). |
| ImageNet pretraining | tested | Without it: 0.612. |
| Fine-tune the whole backbone | tested | Frozen backbone: 0.675. |
| Two linear heads on one backbone | tested | Freshness-only training scored 0.709, so adding produce type has no measurable cost. |
| Activations: ReLU and hard-swish, with squeeze-and-excitation | default | Part of the published MobileNetV3 design. The small CNN uses ReLU. |
| Batch normalisation | default | Part of both architectures. |
| Dropout 0.2 before the heads | tested | 0.5 scored 0.710 against 0.711: no clear difference. |
| Softmax on each head | reasoned | The classes within a task exclude each other. |

### Training

| Choice | Basis | Why |
|---|---|---|
| Cross-entropy per head, the two added with weight 1 | reasoned | Standard for exclusive classes. The weight was not tuned. |
| No label smoothing | tested | Smoothing 0.1 scored 0.702 against 0.711. |
| No class weighting | tested | The three stages are fairly balanced. Inverse-frequency weights scored 0.706 against 0.711. |
| AdamW | default | No other optimiser was tried. |
| Weight decay 0.01 | tested | 0.001 scored 0.716 and 0.05 scored 0.715 against 0.711: no clear difference. |
| One-cycle schedule | reasoned | Warms up, then decays the rate within a fixed number of epochs. No other schedule was tried. |
| Peak learning rate 0.0003 | tested | Chosen as ten times below the from-scratch rate. 0.0001 scored 0.706 and 0.001 scored 0.684: neither did better. |
| Batch size 32 | tested | EfficientNet-B0 at 64 ran out of memory on the 16 GB laptop, so both backbones use 32. 16 scored 0.711, the same. |
| Up to 30 epochs, stop after 8 without improvement in validation macro-F1 | reasoned | The metric we report decides when to stop. |
| Fixed random seed; final recipe repeated with seeds 42, 1 and 2 | reasoned | Shows run-to-run noise. Seed 42 was named as the served model before any test result. |

### Confidence

| Choice | Basis | Why |
|---|---|---|
| Temperature scaling (T = 2.98), fitted on validation | tested | Calibration error on test falls from 0.141 to 0.070. |
| Answer "uncertain" below 57% confidence | reasoned | The lowest threshold at which answered validation images were 80% correct. On test it answers 66% of photos and 85% of those are right. |

**Limit:** on another dataset (FruQ-DB) the same threshold answers 25% of frames and only 51% of those are right. "Uncertain" does not protect against photos unlike the training data.

### What was not tuned

Settings were changed one at a time with one seed each, so interactions between them were not tested. The loss weight, optimiser, schedule and augmentation strengths were not searched, and ConvNeXt-Tiny was not run. The hyperparameter runs came after the test split had been read; by a rule written beforehand the served model was not changed.
