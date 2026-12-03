# 1. Business Understanding

**Status:** done. Targets were written down after the results were known, so they are recorded as such.

## Problem
People judge the freshness of produce by eye. A photo-based estimate of freshness and remaining shelf life could help households and small sellers use food before it spoils.

## Users
Households and small sellers with a smartphone.

## Question
Does a score measured on a cleanly split test set hold up under other conditions?

## Inputs and outputs
- Input: one RGB photo of one fruit or vegetable (JPEG, PNG or WebP).
- Output: produce type (8 kinds), freshness stage with confidence or "uncertain", shelf-life range, Grad-CAM heatmap.

## Success measures
| Measure | How it is judged |
|---|---|
| Freshness macro-F1 | Compared with a small CNN baseline and with always guessing the largest class |
| Answered accuracy | At least 80% on validation among photos the app answers |
| Time per photo | Fast enough for interactive use (about a second or less on a CPU) |
| Honesty | Report how performance changes outside the training dataset, including failures |

No numeric macro-F1 target was fixed in advance, and these targets must not be read as goals that predicted the outcome.

## Out of scope
Food-safety decisions, more than one item per photo, produce types outside the eight.
