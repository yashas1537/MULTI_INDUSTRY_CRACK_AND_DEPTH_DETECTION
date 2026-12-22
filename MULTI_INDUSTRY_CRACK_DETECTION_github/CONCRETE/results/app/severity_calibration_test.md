# Concrete severity rule calibration (test split, 1245 images, YOLO predictions)

Model: concrete2_best.pt (conf 0.05). Rules version: concrete 1.0 (calibrated 13 Dec 2026, concrete2 @0.05)

Only images where the model found a crack are used for the percentiles below.

| Metric | 25% | 50% | 75% | 90% | 97% | max |
|---|---|---|---|---|---|---|
| crack_count | 1.00 | 2.00 | 4.00 | 6.00 | 9.00 | 15.00 |
| longest_length_pct | 45.98 | 68.48 | 71.70 | 78.34 | 84.34 | 96.22 |
| max_width_px | 7.80 | 10.20 | 15.30 | 23.10 | 38.41 | 98.00 |
| total_area_pct | 1.32 | 1.91 | 2.83 | 4.30 | 7.93 | 18.93 |
| branch_points | 0.00 | 0.00 | 0.00 | 1.00 | 3.00 | 9.00 |
| score | 4.00 | 5.00 | 7.00 | 9.00 | 11.00 | 13.00 |

| Level | Images | Share | CrackSeg9k share | Ozgenel share |
|---|---|---|---|---|
| None | 382 | 30.7% | 30.6% | 30.7% |
| Low | 326 | 26.2% | 28.8% | 23.6% |
| Medium | 384 | 30.8% | 34.8% | 26.9% |
| High | 123 | 9.9% | 4.9% | 14.8% |
| Critical | 30 | 2.4% | 0.8% | 4.0% |

Examples: {"Low": ["cs9k_noncrack_noncrack_concrete_wall_0_0.png", "cs9k_noncrack_noncrack_concrete_wall_0_1.png", "cs9k_noncrack_noncrack_concrete_wall_0_2.png", "cs9k_noncrack_noncrack_concrete_wall_0_3.png", "cs9k_noncrack_noncrack_concrete_wall_43_10.png", "cs9k_noncrack_noncrack_concrete_wall_43_12.png"], "None": ["cs9k_noncrack_noncrack_concrete_wall_101_0.png", "cs9k_noncrack_noncrack_concrete_wall_101_1.png", "cs9k_noncrack_noncrack_concrete_wall_101_10.png", "cs9k_noncrack_noncrack_concrete_wall_101_11.png", "cs9k_noncrack_noncrack_concrete_wall_101_2.png", "cs9k_noncrack_noncrack_concrete_wall_101_3.png"], "High": ["cs9k_noncrack_noncrack_concrete_wall_79_0.png", "cs9k_Rissbilder_for_Florian_9S6A2808_26_1297_2530_3365.png", "cs9k_Rissbilder_for_Florian_9S6A2808_385_964_2352_2584.png", "cs9k_Rissbilder_for_Florian_9S6A2808_600_411_3235_3196.png", "cs9k_Rissbilder_for_Florian_9S6A2808_860_1782_2496_2905.png", "cs9k_Rissbilder_for_Florian_9S6A2808_962_1799_2773_2557.png"], "Medium": ["cs9k_noncrack_noncrack_concrete_wall_79_3.png", "cs9k_Rissbilder_for_Florian_9S6A2802_0_0_5760_3840.png", "cs9k_Rissbilder_for_Florian_9S6A2802_1473_189_3181_3391.png", "cs9k_Rissbilder_for_Florian_9S6A2802_1534_218_2812_3220.png", "cs9k_Rissbilder_for_Florian_9S6A2802_1604_282_3161_3489.png", "cs9k_Rissbilder_for_Florian_9S6A2802_185_24_4472_3426.png"], "Critical": ["cs9k_Rissbilder_for_Florian_9S6A2808_120_1458_2754_2230.png", "cs9k_Volker_DSC01637_0_0_1824_2736.png", "cs9k_Volker_DSC01637_19_748_1394_1408.png", "cs9k_Volker_DSC01637_503_423_1277_1391.png", "cs9k_Volker_DSC01637_96_410_1682_1876.png", "oz_246_s25_0_0.png"]}
