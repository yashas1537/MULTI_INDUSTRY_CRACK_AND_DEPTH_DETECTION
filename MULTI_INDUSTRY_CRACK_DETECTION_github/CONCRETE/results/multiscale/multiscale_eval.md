# Multi-scale detection (quick fix, no training) - CONCRETE

Model `PROJECT/CONCRETE_CRACK_AI/checkpoints/concrete2/concrete2_best.pt` at confidence 0.05. Setting chosen on Validation (best mean F1): **+ tiles (big photos), extra conf 0.4**. Wide-crack pictures = ground-truth crack wider than 2 % of the short side.

## Validation (used to choose)

| Setting | mean F1 over val sets |
|---|---|
| current (whole photo only) | 0.7598 |
| + shrunk 1/2, extra conf 0.05 | 0.7239 |
| + shrunk 1/2, extra conf 0.2 | 0.7256 |
| + shrunk 1/2, extra conf 0.4 | 0.7283 |
| + shrunk 1/2 + 1/3, extra conf 0.05 | 0.6545 |
| + shrunk 1/2 + 1/3, extra conf 0.2 | 0.6689 |
| + shrunk 1/2 + 1/3, extra conf 0.4 | 0.6764 |
| + tiles (big photos), extra conf 0.05 | 0.7694 |
| + tiles (big photos), extra conf 0.2 | 0.7698 |
| + tiles (big photos), extra conf 0.4 **(chosen)** | 0.7701 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.05 | 0.6568 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.2 | 0.6714 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.4 | 0.6793 |

## Validation sets in detail: current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_val | 690 (35) | 0.5908 / 0.5806 / 0.4141 / 0.5857 | 0.5908 / 0.5806 / 0.4141 / 0.5857 | 0.6415 / 0.7816 | 0.6415 / 0.7816 |
| ozgenel_tiles_val | 810 (122) | 0.8896 / 0.8858 / 0.7981 / 0.8877 | 0.8896 / 0.8858 / 0.7981 / 0.8877 | 0.8279 / 0.9058 | 0.8279 / 0.9058 |
| ozgenel_full_val | 60 (0) | 0.757 / 0.8619 / 0.6751 / 0.8061 | 0.7523 / 0.9428 / 0.7195 / 0.8369 | - | - |

## Test (never used to choose): current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_test | 617 (40) | 0.5354 / 0.6778 / 0.4268 / 0.5983 | 0.5354 / 0.6778 / 0.4268 / 0.5983 | 0.5141 / 0.6791 | 0.5141 / 0.6791 |
| ozgenel_tiles_test | 628 (217) | 0.8849 / 0.8384 / 0.756 / 0.861 | 0.8849 / 0.8384 / 0.756 / 0.861 | 0.7512 / 0.8579 | 0.7512 / 0.8579 |
| ozgenel_full_test | 44 (4) | 0.7598 / 0.8359 / 0.6612 / 0.796 | 0.7266 / 0.9116 / 0.6788 / 0.8087 | 0.5389 / 0.7003 | 0.6714 / 0.8034 |
