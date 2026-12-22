# SOLAR severity calibration

Model `solar1`, app confidence 0.15. Thresholds chosen on the **Validation** split only (329 pictures): 'large' = the 75th percentile of the covered area of that class among Validation pictures that contain it (ground-truth boxes).

| Class | Validation pictures with it | median area % | chosen 'large' threshold % |
|---|---|---|---|
| Physical Damage | 142 | 30.3 | 48.8 |
| Defective | 119 | 79.1 | 98.1 |
| Dusty | 75 | 59.4 | 74.3 |
| Bird Drop | 21 | 16.9 | 37.7 |
| Snow | 26 | 27.9 | 49.0 |

## Test split (328 pictures) - measured only, nothing chosen here

Same level as from the ground-truth boxes: **76.2 %**; within one level: **97.3 %**.

Rows = level from ground-truth boxes, columns = level from the model's boxes.

| GT \ model | None | Low | Medium | High | Critical | total |
|---|---|---|---|---|---|---|
| None | 59 | 5 | 3 | 2 | 0 | 69 |
| Low | 0 | 28 | 25 | 1 | 0 | 54 |
| Medium | 1 | 4 | 45 | 9 | 0 | 59 |
| High | 2 | 0 | 3 | 86 | 16 | 107 |
| Critical | 0 | 0 | 0 | 7 | 32 | 39 |

Share of Test pictures per level (model): None 18.9 %, Low 11.3 %, Medium 23.2 %, High 32.0 %, Critical 14.6 %
