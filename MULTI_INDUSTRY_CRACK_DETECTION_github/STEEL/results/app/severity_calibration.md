# Severity rule calibration (Test split, YOLO predictions)

Rules version: 1.0 (calibrated 11 Dec 2026)

| Metric | 25% | 50% | 75% | 90% | 97% | max |
|---|---|---|---|---|---|---|
| crack_count | 1.00 | 2.00 | 4.00 | 6.00 | 9.00 | 14.00 |
| longest_length_pct | 24.42 | 47.71 | 69.95 | 71.38 | 73.60 | 82.96 |
| max_width_px | 6.33 | 7.90 | 10.47 | 13.71 | 21.35 | 34.90 |
| total_area_pct | 0.77 | 1.26 | 1.78 | 2.50 | 3.17 | 6.05 |
| branch_points | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 3.00 |
| score | 2.00 | 3.50 | 5.00 | 6.00 | 8.00 | 11.00 |

| Level | Images | Share |
|---|---|---|
| None | 7 | 1.3% |
| Low | 258 | 48.7% |
| Medium | 227 | 42.8% |
| High | 34 | 6.4% |
| Critical | 4 | 0.8% |

Examples: {"Low": ["000001.png", "000003.png", "000004.png", "000007.png", "000008.png", "000010.png"], "High": ["000002.png", "000009.png", "000034.png", "000038.png", "000081.png", "000102.png"], "Medium": ["000005.png", "000006.png", "000011.png", "000015.png", "000016.png", "000017.png"], "Critical": ["000051.png", "000436.png", "000440.png", "000488.png"], "None": ["000120.png", "000127.png", "000198.png", "000437.png", "000448.png", "000481.png"]}
