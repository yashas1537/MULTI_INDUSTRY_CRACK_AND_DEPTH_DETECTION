# Concrete severity re-check after model change

Old `concrete2_best.pt` vs new `concrete4_best.pt`, confidence 0.05, rules vconcrete 1.0 (calibrated 13 Dec 2026, concrete2 @0.05) (unchanged). Validation decides; Test is only measured.

## Validation (1500 images)

| Level | old model | new model |
|---|---|---|
| None | 30.9 % | 30.5 % |
| Low | 31.1 % | 31.4 % |
| Medium | 29.7 % | 29.5 % |
| High | 7.5 % | 7.9 % |
| Critical | 0.7 % | 0.7 % |

Same level for 83.6 % of images; 14 images differ by 2+ levels; largest share change 0.4 points.

## Test (1245 images)

| Level | old model | new model |
|---|---|---|
| None | 30.7 % | 30.2 % |
| Low | 26.2 % | 26.3 % |
| Medium | 30.8 % | 30.0 % |
| High | 9.9 % | 11.2 % |
| Critical | 2.4 % | 2.2 % |

Same level for 81.8 % of images; 6 images differ by 2+ levels; largest share change 1.3 points.

