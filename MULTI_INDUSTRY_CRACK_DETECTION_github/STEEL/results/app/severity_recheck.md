# Severity re-check after model change

Old `experiment6_best.pt` vs new `experiment7_best.pt`, confidence 0.25, rules v1.0 (calibrated 11 Dec 2026) (unchanged). Validation decides; Test is only measured.

## Validation (525 images)

| Level | old model | new model |
|---|---|---|
| None | 0.6 % | 0.4 % |
| Low | 47.6 % | 49.5 % |
| Medium | 42.1 % | 41.1 % |
| High | 9.3 % | 8.6 % |
| Critical | 0.4 % | 0.4 % |

Same level for 87.4 % of images; 0 images differ by 2+ levels; largest share change 1.9 points.

## Test (530 images)

| Level | old model | new model |
|---|---|---|
| None | 1.3 % | 1.5 % |
| Low | 48.7 % | 49.1 % |
| Medium | 42.8 % | 41.7 % |
| High | 6.4 % | 6.6 % |
| Critical | 0.8 % | 1.1 % |

Same level for 86.4 % of images; 2 images differ by 2+ levels; largest share change 1.1 points.

