# Multi-scale detection (quick fix, no training) - STEEL

Model `D:\MULTI_INDUSTRY_CRACK_DETECTION\STEEL\PROJECT\STEEL_CRACK_AI\checkpoints\experiment7\experiment7_best.pt` at confidence 0.25. Setting chosen on Validation (best mean F1): **+ tiles (big photos), extra conf 0.4**. Wide-crack pictures = ground-truth crack wider than 2 % of the short side.

## Validation (used to choose)

| Setting | mean F1 over val sets |
|---|---|
| current (whole photo only) | 0.697 |
| + shrunk 1/2, extra conf 0.25 | 0.6796 |
| + shrunk 1/2, extra conf 0.4 | 0.6846 |
| + shrunk 1/2, extra conf 0.6 | 0.6918 |
| + shrunk 1/2 + 1/3, extra conf 0.25 | 0.645 |
| + shrunk 1/2 + 1/3, extra conf 0.4 | 0.6574 |
| + shrunk 1/2 + 1/3, extra conf 0.6 | 0.6865 |
| + tiles (big photos), extra conf 0.25 | 0.7234 |
| + tiles (big photos), extra conf 0.4 **(chosen)** | 0.73 |
| + tiles (big photos), extra conf 0.6 | 0.7196 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.25 | 0.6708 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.4 | 0.6853 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.6 | 0.7075 |

## Validation sets in detail: current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| steel_ours_val | 525 (65) | 0.9124 / 0.8869 / 0.8173 / 0.8994 | 0.9124 / 0.8869 / 0.8173 / 0.8994 | 0.8772 / 0.9346 | 0.8772 / 0.9346 |
| zenodo_val | 185 (4) | 0.9105 / 0.8164 / 0.7557 / 0.8609 | 0.9105 / 0.8164 / 0.7557 / 0.8609 | 0.8813 / 0.9369 | 0.8813 / 0.9369 |
| csb_tiles_val | 254 (17) | 0.6651 / 0.7281 / 0.5328 / 0.6952 | 0.6651 / 0.7281 / 0.5328 / 0.6952 | 0.6656 / 0.7992 | 0.6656 / 0.7992 |
| csb_full_val | 94 (0) | 0.5536 / 0.2375 / 0.1993 / 0.3324 | 0.4233 / 0.5149 / 0.3026 / 0.4646 | - | - |

## Test (never used to choose): current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| steel_ours_test | 530 (61) | 0.8876 / 0.862 / 0.7772 / 0.8746 | 0.8876 / 0.862 / 0.7772 / 0.8746 | 0.8577 / 0.9234 | 0.8577 / 0.9234 |
| zenodo_test | 1865 (27) | 0.9029 / 0.8447 / 0.7744 / 0.8729 | 0.9029 / 0.8447 / 0.7744 / 0.8729 | 0.9054 / 0.9503 | 0.9054 / 0.9503 |
| csb_tiles_test | 280 (33) | 0.6665 / 0.7474 / 0.544 / 0.7046 | 0.6665 / 0.7474 / 0.544 / 0.7046 | 0.6916 / 0.8177 | 0.6916 / 0.8177 |
| csb_full_test | 106 (0) | 0.3065 / 0.182 / 0.1289 / 0.2284 | 0.2698 / 0.4205 / 0.1967 / 0.3287 | - | - |
