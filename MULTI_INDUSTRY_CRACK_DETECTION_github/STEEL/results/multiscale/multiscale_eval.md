# Multi-scale detection (quick fix, no training) - STEEL

Model `PROJECT/STEEL_CRACK_AI/checkpoints/experiment6/experiment6_best.pt` at confidence 0.25. Setting chosen on Validation (best mean F1): **+ tiles (big photos), extra conf 0.4**. Wide-crack pictures = ground-truth crack wider than 2 % of the short side.

## Validation (used to choose)

| Setting | mean F1 over val sets |
|---|---|
| current (whole photo only) | 0.6391 |
| + shrunk 1/2, extra conf 0.25 | 0.5972 |
| + shrunk 1/2, extra conf 0.4 | 0.6144 |
| + shrunk 1/2, extra conf 0.6 | 0.6229 |
| + shrunk 1/2 + 1/3, extra conf 0.25 | 0.5617 |
| + shrunk 1/2 + 1/3, extra conf 0.4 | 0.5812 |
| + shrunk 1/2 + 1/3, extra conf 0.6 | 0.6066 |
| + tiles (big photos), extra conf 0.25 | 0.6601 |
| + tiles (big photos), extra conf 0.4 **(chosen)** | 0.6612 |
| + tiles (big photos), extra conf 0.6 | 0.654 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.25 | 0.5734 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.4 | 0.5974 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.6 | 0.62 |

## Validation sets in detail: current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| steel_ours_val | 525 (65) | 0.9013 / 0.8936 / 0.8139 / 0.8974 | 0.9013 / 0.8936 / 0.8139 / 0.8974 | 0.884 / 0.9384 | 0.884 / 0.9384 |
| zenodo_val | 185 (4) | 0.903 / 0.8172 / 0.7512 / 0.8579 | 0.903 / 0.8172 / 0.7512 / 0.8579 | 0.8865 / 0.9398 | 0.8865 / 0.9398 |
| csb_tiles_val | 254 (17) | 0.5651 / 0.7419 / 0.4722 / 0.6415 | 0.5651 / 0.7419 / 0.4722 / 0.6415 | 0.6577 / 0.7935 | 0.6577 / 0.7935 |
| csb_full_val | 94 (0) | 0.1184 / 0.2448 / 0.0867 / 0.1596 | 0.1578 / 0.5799 / 0.1416 / 0.248 | - | - |

## Test (never used to choose): current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| steel_ours_test | 530 (61) | 0.8807 / 0.8713 / 0.7793 / 0.8759 | 0.8807 / 0.8713 / 0.7793 / 0.8759 | 0.8577 / 0.9234 | 0.8577 / 0.9234 |
| zenodo_test | 1865 (27) | 0.8991 / 0.8498 / 0.7758 / 0.8737 | 0.8991 / 0.8498 / 0.7758 / 0.8737 | 0.8999 / 0.9473 | 0.8999 / 0.9473 |
| csb_tiles_test | 280 (33) | 0.6328 / 0.7372 / 0.5163 / 0.681 | 0.6328 / 0.7372 / 0.5163 / 0.681 | 0.6683 / 0.8012 | 0.6683 / 0.8012 |
| csb_full_test | 106 (0) | 0.1013 / 0.2531 / 0.078 / 0.1447 | 0.141 / 0.5773 / 0.1278 / 0.2267 | - | - |
