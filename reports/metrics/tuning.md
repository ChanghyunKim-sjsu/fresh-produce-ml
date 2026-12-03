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
