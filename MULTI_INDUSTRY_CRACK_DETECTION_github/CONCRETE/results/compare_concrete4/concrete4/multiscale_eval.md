# Multi-scale detection (quick fix, no training) - CONCRETE

Model `D:\MULTI_INDUSTRY_CRACK_DETECTION\CONCRETE\PROJECT\CONCRETE_CRACK_AI\checkpoints\concrete4\concrete4_best.pt` at confidence 0.05. Setting chosen on Validation (best mean F1): **current (whole photo only)**. Wide-crack pictures = ground-truth crack wider than 2 % of the short side.

## Validation (used to choose)

| Setting | mean F1 over val sets |
|---|---|
| current (whole photo only) **(chosen)** | 0.7236 |
| + shrunk 1/2, extra conf 0.05 | 0.6783 |
| + shrunk 1/2, extra conf 0.2 | 0.6918 |
| + shrunk 1/2, extra conf 0.4 | 0.6934 |
| + shrunk 1/2 + 1/3, extra conf 0.05 | 0.634 |
| + shrunk 1/2 + 1/3, extra conf 0.2 | 0.6575 |
| + shrunk 1/2 + 1/3, extra conf 0.4 | 0.6651 |
| + tiles (big photos), extra conf 0.05 | 0.7138 |
| + tiles (big photos), extra conf 0.2 | 0.7192 |
| + tiles (big photos), extra conf 0.4 | 0.7219 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.05 | 0.6261 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.2 | 0.6531 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.4 | 0.6623 |

## Validation sets in detail: current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_val | 690 (35) | 0.6064 / 0.5697 / 0.4159 / 0.5875 | 0.6064 / 0.5697 / 0.4159 / 0.5875 | 0.6605 / 0.7955 | 0.6605 / 0.7955 |
| ozgenel_tiles_val | 810 (122) | 0.8852 / 0.8879 / 0.7962 / 0.8866 | 0.8852 / 0.8879 / 0.7962 / 0.8866 | 0.8226 / 0.9027 | 0.8226 / 0.9027 |
| ozgenel_full_val | 60 (0) | 0.7749 / 0.8625 / 0.6897 / 0.8164 | 0.7749 / 0.8625 / 0.6897 / 0.8164 | - | - |
| deepcrack_val | 49 (13) | 0.64 / 0.8576 / 0.5785 / 0.733 | 0.64 / 0.8576 / 0.5785 / 0.733 | 0.6748 / 0.8058 | 0.6748 / 0.8058 |
| sut_full_val | 20 (0) | 0.6756 / 0.8267 / 0.5918 / 0.7435 | 0.6756 / 0.8267 / 0.5918 / 0.7435 | - | - |
| damsegment_val | 218 (34) | 0.5922 / 0.7822 / 0.5083 / 0.674 | 0.5922 / 0.7822 / 0.5083 / 0.674 | 0.6202 / 0.7656 | 0.6202 / 0.7656 |
| mdmcs_val | 15 (4) | 0.7373 / 0.9675 / 0.7194 / 0.8368 | 0.7373 / 0.9675 / 0.7194 / 0.8368 | 0.8854 / 0.9392 | 0.8854 / 0.9392 |
| rc1841_val | 49 (25) | 0.6642 / 0.4153 / 0.3433 / 0.5111 | 0.6642 / 0.4153 / 0.3433 / 0.5111 | 0.3017 / 0.4635 | 0.3017 / 0.4635 |

## Test (never used to choose): current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_test | 617 (40) | 0.5376 / 0.6581 / 0.4202 / 0.5917 | 0.5376 / 0.6581 / 0.4202 / 0.5917 | 0.5243 / 0.6879 | 0.5243 / 0.6879 |
| ozgenel_tiles_test | 628 (217) | 0.8706 / 0.8573 / 0.7604 / 0.8639 | 0.8706 / 0.8573 / 0.7604 / 0.8639 | 0.7573 / 0.8619 | 0.7573 / 0.8619 |
| ozgenel_full_test | 44 (4) | 0.7651 / 0.8699 / 0.6865 / 0.8141 | 0.7651 / 0.8699 / 0.6865 / 0.8141 | 0.6104 / 0.758 | 0.6104 / 0.758 |
| deepcrack_test | 237 (116) | 0.7901 / 0.8293 / 0.6796 / 0.8092 | 0.7901 / 0.8293 / 0.6796 / 0.8092 | 0.7161 / 0.8345 | 0.7161 / 0.8345 |
| sut_full_test | 20 (1) | 0.606 / 0.7974 / 0.5252 / 0.6887 | 0.606 / 0.7974 / 0.5252 / 0.6887 | 0.552 / 0.7113 | 0.552 / 0.7113 |
| damsegment_test | 217 (27) | 0.576 / 0.7748 / 0.4934 / 0.6608 | 0.576 / 0.7748 / 0.4934 / 0.6608 | 0.6118 / 0.7591 | 0.6118 / 0.7591 |
| mdmcs_test | 12 (5) | 0.8208 / 0.9718 / 0.8017 / 0.8899 | 0.8208 / 0.9718 / 0.8017 / 0.8899 | 0.8511 / 0.9196 | 0.8511 / 0.9196 |
| rc1841_test | 63 (26) | 0.7977 / 0.712 / 0.6031 / 0.7524 | 0.7977 / 0.712 / 0.6031 / 0.7524 | 0.6564 / 0.7925 | 0.6564 / 0.7925 |
| big_crack_examples | 6 (0) | 0.0 / 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 / 0.0 | - | - |
