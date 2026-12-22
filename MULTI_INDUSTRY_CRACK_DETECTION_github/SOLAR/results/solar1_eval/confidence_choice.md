# Confidence threshold chosen on the VALIDATION split

Model `solar1_best.pt`; boxes matched per class at IoU >= 0.5. Mean over the 6 classes.

| conf | mean precision | mean recall | mean F1 |
|---|---|---|---|
| 0.05 | 0.333 | 0.643 | 0.435 |
| 0.1 | 0.450 | 0.575 | 0.501 |
| 0.15 | 0.524 | 0.527 | 0.521 **(chosen)** |
| 0.2 | 0.565 | 0.483 | 0.512 |
| 0.25 | 0.622 | 0.428 | 0.494 |
| 0.3 | 0.663 | 0.383 | 0.467 |
| 0.35 | 0.678 | 0.335 | 0.430 |
| 0.4 | 0.732 | 0.308 | 0.410 |
| 0.5 | 0.780 | 0.253 | 0.360 |
| 0.6 | 0.801 | 0.202 | 0.302 |
