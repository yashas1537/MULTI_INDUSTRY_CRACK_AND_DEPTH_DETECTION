# Concrete severity rule calibration (val split, 1500 images, YOLO predictions)

Model: concrete2_best.pt (conf 0.05). Rules version: concrete 1.0 (calibrated 13 Dec 2026, concrete2 @0.05)

Only images where the model found a crack are used for the percentiles below.

| Metric | 25% | 50% | 75% | 90% | 97% | max |
|---|---|---|---|---|---|---|
| crack_count | 1.00 | 2.00 | 4.00 | 7.00 | 12.00 | 20.00 |
| longest_length_pct | 47.18 | 69.16 | 71.28 | 74.92 | 78.37 | 93.46 |
| max_width_px | 7.20 | 8.70 | 11.70 | 15.45 | 20.79 | 138.00 |
| total_area_pct | 1.16 | 1.65 | 2.35 | 3.13 | 4.31 | 26.47 |
| branch_points | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 7.00 |
| score | 3.00 | 5.00 | 6.00 | 8.00 | 9.00 | 13.00 |

| Level | Images | Share | CrackSeg9k share | Ozgenel share |
|---|---|---|---|---|
| None | 464 | 30.9% | 32.2% | 29.9% |
| Low | 466 | 31.1% | 24.5% | 36.7% |
| Medium | 446 | 29.7% | 33.9% | 26.2% |
| High | 113 | 7.5% | 9.1% | 6.2% |
| Critical | 11 | 0.7% | 0.3% | 1.1% |

Examples: {"None": ["cs9k_noncrack_noncrack_concrete_wall_102_0.png", "cs9k_noncrack_noncrack_concrete_wall_102_1.png", "cs9k_noncrack_noncrack_concrete_wall_102_2.png", "cs9k_noncrack_noncrack_concrete_wall_102_3.png", "cs9k_noncrack_noncrack_concrete_wall_102_4.png", "cs9k_noncrack_noncrack_concrete_wall_102_5.png"], "Low": ["cs9k_noncrack_noncrack_concrete_wall_12_0.png", "cs9k_noncrack_noncrack_concrete_wall_12_1.png", "cs9k_noncrack_noncrack_concrete_wall_12_10.png", "cs9k_noncrack_noncrack_concrete_wall_12_4.png", "cs9k_noncrack_noncrack_concrete_wall_12_5.png", "cs9k_noncrack_noncrack_concrete_wall_12_8.png"], "Medium": ["cs9k_Rissbilder_for_Florian_9S6A2782_10_871_3141_3988.png", "cs9k_Rissbilder_for_Florian_9S6A2782_113_533_3646_3356.png", "cs9k_Rissbilder_for_Florian_9S6A2782_207_669_3338_3601.png", "cs9k_Rissbilder_for_Florian_9S6A2782_20_1185_3557_3317.png", "cs9k_Rissbilder_for_Florian_9S6A2782_28_447_3483_4080.png", "cs9k_Rissbilder_for_Florian_9S6A2782_312_1490_2152_2793.png"], "High": ["cs9k_Rissbilder_for_Florian_9S6A2782_138_1828_2711_2269.png", "cs9k_Rissbilder_for_Florian_9S6A2782_251_2560_2995_2852.png", "cs9k_Rissbilder_for_Florian_9S6A2782_29_2256_3349_3071.png", "cs9k_Rissbilder_for_Florian_9S6A2782_351_244_3241_3982.png", "cs9k_Rissbilder_for_Florian_9S6A2782_791_812_2594_2947.png", "cs9k_Rissbilder_for_Florian_9S6A2798_1187_2443_2573_2349.png"], "Critical": ["cs9k_Rissbilder_for_Florian_9S6A2799_323_2521_3144_2912.png", "cs9k_Volker_DSC01676_517_239_1158_933.png", "oz_023_s25_0_0.png", "oz_273_s50_512_512.png", "oz_274_s50_512_1024.png", "oz_274_s50_512_1120.png"]}
