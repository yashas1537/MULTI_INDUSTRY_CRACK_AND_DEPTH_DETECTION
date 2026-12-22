# Multi-scale detection (quick fix, no training) - CONCRETE

Model `D:\MULTI_INDUSTRY_CRACK_DETECTION\CONCRETE\PROJECT\CONCRETE_CRACK_AI\checkpoints\concrete2\concrete2_best.pt` at confidence 0.05. Setting chosen on Validation (best mean F1): **+ tiles (big photos), extra conf 0.4**. Wide-crack pictures = ground-truth crack wider than 2 % of the short side.

## Validation (used to choose)

| Setting | mean F1 over val sets |
|---|---|
| current (whole photo only) | 0.5391 |
| + shrunk 1/2, extra conf 0.05 | 0.5095 |
| + shrunk 1/2, extra conf 0.2 | 0.5126 |
| + shrunk 1/2, extra conf 0.4 | 0.5169 |
| + shrunk 1/2 + 1/3, extra conf 0.05 | 0.4636 |
| + shrunk 1/2 + 1/3, extra conf 0.2 | 0.4747 |
| + shrunk 1/2 + 1/3, extra conf 0.4 | 0.4831 |
| + tiles (big photos), extra conf 0.05 | 0.5358 |
| + tiles (big photos), extra conf 0.2 | 0.542 |
| + tiles (big photos), extra conf 0.4 **(chosen)** | 0.5421 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.05 | 0.4592 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.2 | 0.4746 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.4 | 0.4831 |

## Validation sets in detail: current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_val | 690 (35) | 0.5908 / 0.5806 / 0.4141 / 0.5857 | 0.5908 / 0.5806 / 0.4141 / 0.5857 | 0.6415 / 0.7816 | 0.6415 / 0.7816 |
| ozgenel_tiles_val | 810 (122) | 0.8896 / 0.8858 / 0.7981 / 0.8877 | 0.8896 / 0.8858 / 0.7981 / 0.8877 | 0.8279 / 0.9058 | 0.8279 / 0.9058 |
| ozgenel_full_val | 60 (0) | 0.757 / 0.8619 / 0.6751 / 0.8061 | 0.7523 / 0.9428 / 0.7195 / 0.8369 | - | - |
| deepcrack_val | 49 (13) | 0.5031 / 0.9379 / 0.4868 / 0.6549 | 0.5031 / 0.9379 / 0.4868 / 0.6549 | 0.6249 / 0.7692 | 0.6249 / 0.7692 |
| sut_full_val | 20 (0) | 0.5358 / 0.7954 / 0.4709 / 0.6403 | 0.5036 / 0.8554 / 0.4641 / 0.6339 | - | - |
| damsegment_val | 218 (34) | 0.1623 / 0.563 / 0.1442 / 0.252 | 0.1623 / 0.563 / 0.1442 / 0.252 | 0.1913 / 0.3211 | 0.1913 / 0.3211 |
| mdmcs_val | 15 (4) | 0.1568 / 0.981 / 0.1563 / 0.2703 | 0.1568 / 0.981 / 0.1563 / 0.2703 | 0.1873 / 0.3154 | 0.1873 / 0.3154 |
| rc1841_val | 49 (25) | 0.1414 / 0.4538 / 0.1208 / 0.2156 | 0.1414 / 0.4538 / 0.1208 / 0.2156 | 0.1835 / 0.3101 | 0.1835 / 0.3101 |

## Test (never used to choose): current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_test | 617 (40) | 0.5354 / 0.6778 / 0.4268 / 0.5983 | 0.5354 / 0.6778 / 0.4268 / 0.5983 | 0.5141 / 0.6791 | 0.5141 / 0.6791 |
| ozgenel_tiles_test | 628 (217) | 0.8849 / 0.8384 / 0.756 / 0.861 | 0.8849 / 0.8384 / 0.756 / 0.861 | 0.7512 / 0.8579 | 0.7512 / 0.8579 |
| ozgenel_full_test | 44 (4) | 0.7598 / 0.8359 / 0.6612 / 0.796 | 0.7266 / 0.9116 / 0.6788 / 0.8087 | 0.5389 / 0.7003 | 0.6714 / 0.8034 |
| deepcrack_test | 237 (116) | 0.4836 / 0.9578 / 0.4736 / 0.6427 | 0.4836 / 0.9578 / 0.4736 / 0.6427 | 0.56 / 0.718 | 0.56 / 0.718 |
| sut_full_test | 20 (1) | 0.6237 / 0.6678 / 0.476 / 0.645 | 0.6037 / 0.7137 / 0.486 / 0.6541 | 0.5804 / 0.7345 | 0.6125 / 0.7597 |
| damsegment_test | 217 (27) | 0.1857 / 0.488 / 0.1554 / 0.269 | 0.1857 / 0.488 / 0.1554 / 0.269 | 0.2861 / 0.4449 | 0.2861 / 0.4449 |
| mdmcs_test | 12 (5) | 0.6824 / 0.992 / 0.6786 / 0.8086 | 0.6824 / 0.992 / 0.6786 / 0.8086 | 0.7389 / 0.8499 | 0.7389 / 0.8499 |
| rc1841_test | 63 (26) | 0.1175 / 0.8202 / 0.1145 / 0.2055 | 0.1172 / 0.8291 / 0.1145 / 0.2054 | 0.6461 / 0.785 | 0.6461 / 0.785 |
| big_crack_examples | 6 (0) | 0.0 / 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 / 0.0 | - | - |
