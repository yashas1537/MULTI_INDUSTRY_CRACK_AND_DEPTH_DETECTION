# Multi-scale detection (quick fix, no training) - CONCRETE

Model `D:\MULTI_INDUSTRY_CRACK_DETECTION\CONCRETE\PROJECT\CONCRETE_CRACK_AI\checkpoints\concrete3\concrete3_best.pt` at confidence 0.05. Setting chosen on Validation (best mean F1): **+ tiles (big photos), extra conf 0.2**. Wide-crack pictures = ground-truth crack wider than 2 % of the short side.

## Validation (used to choose)

| Setting | mean F1 over val sets |
|---|---|
| current (whole photo only) | 0.5682 |
| + shrunk 1/2, extra conf 0.05 | 0.5445 |
| + shrunk 1/2, extra conf 0.2 | 0.544 |
| + shrunk 1/2, extra conf 0.4 | 0.5467 |
| + shrunk 1/2 + 1/3, extra conf 0.05 | 0.5105 |
| + shrunk 1/2 + 1/3, extra conf 0.2 | 0.5168 |
| + shrunk 1/2 + 1/3, extra conf 0.4 | 0.5237 |
| + tiles (big photos), extra conf 0.05 | 0.5651 |
| + tiles (big photos), extra conf 0.2 **(chosen)** | 0.5721 |
| + tiles (big photos), extra conf 0.4 | 0.5721 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.05 | 0.507 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.2 | 0.5184 |
| + shrunk 1/2 + 1/3 + tiles, extra conf 0.4 | 0.5254 |

## Validation sets in detail: current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_val | 690 (35) | 0.5852 / 0.5506 / 0.396 / 0.5674 | 0.5852 / 0.5506 / 0.396 / 0.5674 | 0.6346 / 0.7764 | 0.6346 / 0.7764 |
| ozgenel_tiles_val | 810 (122) | 0.8647 / 0.9034 / 0.7915 / 0.8836 | 0.8647 / 0.9034 / 0.7915 / 0.8836 | 0.8146 / 0.8978 | 0.8146 / 0.8978 |
| ozgenel_full_val | 60 (0) | 0.7502 / 0.885 / 0.6835 / 0.812 | 0.7371 / 0.9572 / 0.7136 / 0.8328 | - | - |
| deepcrack_val | 49 (13) | 0.6566 / 0.925 / 0.6234 / 0.768 | 0.6566 / 0.925 / 0.6234 / 0.768 | 0.7294 / 0.8435 | 0.7294 / 0.8435 |
| sut_full_val | 20 (0) | 0.5363 / 0.8324 / 0.484 / 0.6523 | 0.5255 / 0.896 / 0.4953 / 0.6625 | - | - |
| damsegment_val | 218 (34) | 0.2383 / 0.3885 / 0.1733 / 0.2954 | 0.2383 / 0.3885 / 0.1733 / 0.2954 | 0.3998 / 0.5712 | 0.3998 / 0.5712 |
| mdmcs_val | 15 (4) | 0.2098 / 0.9585 / 0.2079 / 0.3442 | 0.2098 / 0.9585 / 0.2079 / 0.3442 | 0.3514 / 0.52 | 0.3514 / 0.52 |
| rc1841_val | 49 (25) | 0.1519 / 0.4159 / 0.1252 / 0.2226 | 0.1519 / 0.4159 / 0.1252 / 0.2226 | 0.1875 / 0.3158 | 0.1875 / 0.3158 |

## Test (never used to choose): current vs chosen

| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |
|---|---|---|---|---|---|
| crackseg9k_test | 617 (40) | 0.5174 / 0.6489 / 0.4043 / 0.5758 | 0.5174 / 0.6489 / 0.4043 / 0.5758 | 0.4956 / 0.6627 | 0.4956 / 0.6627 |
| ozgenel_tiles_test | 628 (217) | 0.8635 / 0.8732 / 0.7673 / 0.8683 | 0.8635 / 0.8732 / 0.7673 / 0.8683 | 0.7667 / 0.868 | 0.7667 / 0.868 |
| ozgenel_full_test | 44 (4) | 0.7563 / 0.8695 / 0.6792 / 0.8089 | 0.7166 / 0.9357 / 0.683 / 0.8116 | 0.6103 / 0.758 | 0.6903 / 0.8168 |
| deepcrack_test | 237 (116) | 0.7182 / 0.9093 / 0.6701 / 0.8025 | 0.7182 / 0.9093 / 0.6701 / 0.8025 | 0.7312 / 0.8448 | 0.7312 / 0.8448 |
| sut_full_test | 20 (1) | 0.5953 / 0.8498 / 0.5386 / 0.7001 | 0.5842 / 0.8966 / 0.5473 / 0.7074 | 0.5996 / 0.7497 | 0.6315 / 0.7742 |
| damsegment_test | 217 (27) | 0.2443 / 0.3566 / 0.1696 / 0.29 | 0.2443 / 0.3566 / 0.1696 / 0.29 | 0.3674 / 0.5374 | 0.3674 / 0.5374 |
| mdmcs_test | 12 (5) | 0.7381 / 0.9737 / 0.7236 / 0.8397 | 0.7381 / 0.9737 / 0.7236 / 0.8397 | 0.8153 / 0.8983 | 0.8153 / 0.8983 |
| rc1841_test | 63 (26) | 0.2438 / 0.7928 / 0.2292 / 0.3729 | 0.2413 / 0.7996 / 0.2275 / 0.3707 | 0.5929 / 0.7445 | 0.5929 / 0.7445 |
| big_crack_examples | 6 (0) | 0.0 / 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 / 0.0 | - | - |
