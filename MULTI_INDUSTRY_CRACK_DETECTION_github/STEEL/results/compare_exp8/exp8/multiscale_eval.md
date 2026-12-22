# Multi-scale detection (quick fix, no training) - STEEL

Model `PROJECT\STEEL_CRACK_AI\checkpoints\experiment8\experiment8_best.pt` at confidence 0.25. Setting chosen on Validation (best mean F1): **+ tiles (big photos), extra conf 0.25**. Wide-crack pictures = ground-truth crack wider than 2 % of the short side.

## Validation (used to choose)

| Setting | mean F1 over val sets |
|---|---|
| current (whole photo only) | 0.6798 |
| + shrunk 1/2, extra conf 0.25 | 0.6716 |
| + shrunk 1/2, extra conf 0.4 | 0.6619 |
| + shrunk 1/2, extra conf 0.6 | 0.6743 |
| + shrunk 1/2 + 1/3, extra conf 0.25 | 0.6561 |
| + shrunk 1/2 + 1/3, extra conf 0.4 | 0.6596 |
| + shrunk 1/2 + 1/3, extra conf 0.6 | 0.6618 |
| + tiles (big photos), extra conf 0.25 **(chosen)** | 0.7198 |
| + tiles (big photos), extra conf 0.4 | 0.7084 |
| + tiles (big photos), extra conf 0.6 | 0.6898 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.25 | 0.6859 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.4 | 0.6821 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.6 | 0.6706 |

## Validation sets in detail: current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| steel_ours_val | 525 (65) | 0.9124 / 0.8886 / 0.8188 / 0.9004 | 0.9124 / 0.8886 / 0.8188 / 0.9004 | 0.8819 / 0.9372 | 0.8819 / 0.9372 |
| zenodo_val | 185 (4) | 0.9126 / 0.8202 / 0.7605 / 0.864 | 0.9126 / 0.8202 / 0.7605 / 0.864 | 0.8847 / 0.9388 | 0.8847 / 0.9388 |
| csb_tiles_val | 254 (17) | 0.7522 / 0.5096 / 0.4363 / 0.6075 | 0.7522 / 0.5096 / 0.4363 / 0.6075 | 0.3914 / 0.5626 | 0.3914 / 0.5626 |
| csb_full_val | 94 (0) | 0.6842 / 0.2325 / 0.21 / 0.3471 | 0.4639 / 0.5591 / 0.3397 / 0.5071 | - | - |

## Test (never used to choose): current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| steel_ours_test | 530 (61) | 0.8921 / 0.86 / 0.779 / 0.8758 | 0.8921 / 0.86 / 0.779 / 0.8758 | 0.8301 / 0.9072 | 0.8301 / 0.9072 |
| zenodo_test | 1865 (27) | 0.9009 / 0.852 / 0.779 / 0.8758 | 0.9009 / 0.852 / 0.779 / 0.8758 | 0.9043 / 0.9497 | 0.9043 / 0.9497 |
| csb_tiles_test | 280 (33) | 0.8055 / 0.5611 / 0.4941 / 0.6614 | 0.8055 / 0.5611 / 0.4941 / 0.6614 | 0.5382 / 0.6998 | 0.5382 / 0.6998 |
| csb_full_test | 106 (0) | 0.5673 / 0.1598 / 0.1425 / 0.2494 | 0.4774 / 0.5037 / 0.3247 / 0.4902 | - | - |
| big_crack_examples | 0 (0) | 0.0 / 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 / 0.0 | - | - |
