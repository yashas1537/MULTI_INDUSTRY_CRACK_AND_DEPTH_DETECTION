# Multi-scale detection (quick fix, no training) - CONCRETE

Model `PROJECT\CONCRETE_CRACK_AI\checkpoints\concrete5\concrete5_best.pt` at confidence 0.05. Setting chosen on Validation (best mean F1): **current (whole photo only)**. Wide-crack pictures = ground-truth crack wider than 2 % of the short side.

## Validation (used to choose)

| Setting | mean F1 over val sets |
|---|---|
| current (whole photo only) **(chosen)** | 0.6818 |
| + shrunk 1/2, extra conf 0.05 | 0.63 |
| + shrunk 1/2, extra conf 0.2 | 0.6569 |
| + shrunk 1/2, extra conf 0.4 | 0.6608 |
| + shrunk 1/2 + 1/3, extra conf 0.05 | 0.5928 |
| + shrunk 1/2 + 1/3, extra conf 0.2 | 0.6285 |
| + shrunk 1/2 + 1/3, extra conf 0.4 | 0.6348 |
| + tiles (big photos), extra conf 0.05 | 0.665 |
| + tiles (big photos), extra conf 0.2 | 0.6766 |
| + tiles (big photos), extra conf 0.4 | 0.6766 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.05 | 0.5795 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.2 | 0.623 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.4 | 0.6292 |

## Validation sets in detail: current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_val | 690 (35) | 0.567 / 0.6014 / 0.4121 / 0.5837 | 0.567 / 0.6014 / 0.4121 / 0.5837 | 0.6466 / 0.7854 | 0.6466 / 0.7854 |
| ozgenel_tiles_val | 810 (122) | 0.8834 / 0.8729 / 0.7827 / 0.8781 | 0.8834 / 0.8729 / 0.7827 / 0.8781 | 0.7996 / 0.8886 | 0.7996 / 0.8886 |
| ozgenel_full_val | 60 (0) | 0.7792 / 0.851 / 0.6856 / 0.8135 | 0.7792 / 0.851 / 0.6856 / 0.8135 | - | - |
| deepcrack_val | 49 (13) | 0.6333 / 0.9081 / 0.5951 / 0.7462 | 0.6333 / 0.9081 / 0.5951 / 0.7462 | 0.7495 / 0.8568 | 0.7495 / 0.8568 |
| sut_full_val | 20 (0) | 0.5611 / 0.8125 / 0.4967 / 0.6638 | 0.5611 / 0.8125 / 0.4967 / 0.6638 | - | - |
| damsegment_val | 218 (34) | 0.5933 / 0.7918 / 0.5133 / 0.6783 | 0.5933 / 0.7918 / 0.5133 / 0.6783 | 0.6218 / 0.7668 | 0.6218 / 0.7668 |
| mdmcs_val | 15 (4) | 0.4793 / 0.9544 / 0.4686 / 0.6382 | 0.4793 / 0.9544 / 0.4686 / 0.6382 | 0.4969 / 0.6639 | 0.4969 / 0.6639 |
| rc1841_val | 49 (25) | 0.4869 / 0.4231 / 0.2926 / 0.4528 | 0.4869 / 0.4231 / 0.2926 / 0.4528 | 0.271 / 0.4265 | 0.271 / 0.4265 |

## Test (never used to choose): current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_test | 617 (40) | 0.5098 / 0.6836 / 0.4125 / 0.584 | 0.5098 / 0.6836 / 0.4125 / 0.584 | 0.5329 / 0.6953 | 0.5329 / 0.6953 |
| ozgenel_tiles_test | 628 (217) | 0.8781 / 0.8467 / 0.7577 / 0.8621 | 0.8781 / 0.8467 / 0.7577 / 0.8621 | 0.7543 / 0.86 | 0.7543 / 0.86 |
| ozgenel_full_test | 44 (4) | 0.7764 / 0.8512 / 0.6836 / 0.812 | 0.7764 / 0.8512 / 0.6836 / 0.812 | 0.5909 / 0.7428 | 0.5909 / 0.7428 |
| deepcrack_test | 237 (116) | 0.7902 / 0.8477 / 0.6919 / 0.8179 | 0.7902 / 0.8477 / 0.6919 / 0.8179 | 0.7352 / 0.8474 | 0.7352 / 0.8474 |
| sut_full_test | 20 (1) | 0.5506 / 0.7902 / 0.4804 / 0.649 | 0.5506 / 0.7902 / 0.4804 / 0.649 | 0.5493 / 0.7091 | 0.5493 / 0.7091 |
| damsegment_test | 217 (27) | 0.5786 / 0.7839 / 0.499 / 0.6658 | 0.5786 / 0.7839 / 0.499 / 0.6658 | 0.6093 / 0.7573 | 0.6093 / 0.7573 |
| mdmcs_test | 12 (5) | 0.8135 / 0.9723 / 0.7951 / 0.8859 | 0.8135 / 0.9723 / 0.7951 / 0.8859 | 0.8477 / 0.9176 | 0.8477 / 0.9176 |
| rc1841_test | 63 (26) | 0.6414 / 0.7096 / 0.508 / 0.6738 | 0.6414 / 0.7096 / 0.508 / 0.6738 | 0.6632 / 0.7975 | 0.6632 / 0.7975 |
| big_crack_examples | 6 (0) | 0.0 / 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 / 0.0 | - | - |
