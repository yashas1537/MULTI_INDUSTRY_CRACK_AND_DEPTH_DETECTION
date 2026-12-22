# solar1 vs solar2 - same test sets, same code

Box IoU >= 0.5 per class. AP50 over all confidences; precision (P) / recall (R) at each model's confidence: solar1 0.15 (app setting), solar2 0.2 (chosen on solar2 Validation, mean F1).

## test_old (328 pictures)

| Class | GT boxes | solar1 P | solar2 P | solar1 R | solar2 R | solar1 AP50 | solar2 AP50 | AP50 change |
|---|---|---|---|---|---|---|---|---|
| Bird Drop | 190 | 0.545 | 0.486 | 0.416 | 0.379 | 0.398 | 0.383 | -0.016 |
| Defective | 207 | 0.434 | 0.542 | 0.725 | 0.589 | 0.615 | 0.600 | -0.015 |
| Dusty | 271 | 0.433 | 0.467 | 0.572 | 0.395 | 0.481 | 0.386 | -0.095 |
| Non Defective | 413 | 0.438 | 0.442 | 0.622 | 0.528 | 0.507 | 0.464 | -0.043 |
| Physical Damage | 345 | 0.667 | 0.685 | 0.632 | 0.554 | 0.680 | 0.620 | -0.060 |
| Snow | 179 | 0.503 | 0.540 | 0.553 | 0.419 | 0.437 | 0.433 | -0.004 |
| **Mean** | 1605 | 0.503 | 0.527 | 0.587 | 0.477 | 0.520 | 0.481 | -0.039 |

## test_old_clean (229 pictures)

| Class | GT boxes | solar1 P | solar2 P | solar1 R | solar2 R | solar1 AP50 | solar2 AP50 | AP50 change |
|---|---|---|---|---|---|---|---|---|
| Bird Drop | 125 | 0.566 | 0.495 | 0.376 | 0.384 | 0.385 | 0.395 | +0.010 |
| Defective | 105 | 0.420 | 0.492 | 0.724 | 0.571 | 0.585 | 0.556 | -0.029 |
| Dusty | 161 | 0.344 | 0.460 | 0.460 | 0.429 | 0.408 | 0.431 | +0.023 |
| Non Defective | 257 | 0.426 | 0.464 | 0.572 | 0.529 | 0.449 | 0.517 | +0.069 |
| Physical Damage | 172 | 0.782 | 0.787 | 0.645 | 0.645 | 0.743 | 0.742 | -0.001 |
| Snow | 134 | 0.515 | 0.595 | 0.500 | 0.373 | 0.416 | 0.430 | +0.013 |
| **Mean** | 954 | 0.509 | 0.549 | 0.546 | 0.489 | 0.497 | 0.512 | +0.014 |

## test_new_all (324 pictures)

| Class | GT boxes | solar1 P | solar2 P | solar1 R | solar2 R | solar1 AP50 | solar2 AP50 | AP50 change |
|---|---|---|---|---|---|---|---|---|
| Bird Drop | 351 | 0.267 | 0.590 | 0.091 | 0.430 | 0.078 | 0.420 | +0.342 |
| Defective | 150 | 0.231 | 0.554 | 0.340 | 0.547 | 0.159 | 0.470 | +0.311 |
| Dusty | 189 | 0.346 | 0.621 | 0.249 | 0.460 | 0.216 | 0.520 | +0.304 |
| Non Defective | 90 | 0.056 | 0.618 | 0.533 | 0.756 | 0.343 | 0.763 | +0.420 |
| Physical Damage | 77 | 0.343 | 0.549 | 0.312 | 0.506 | 0.308 | 0.494 | +0.186 |
| Snow | 231 | 0.316 | 0.602 | 0.208 | 0.563 | 0.141 | 0.614 | +0.473 |
| **Mean** | 1088 | 0.260 | 0.589 | 0.289 | 0.544 | 0.207 | 0.547 | +0.339 |

## test_dfs (140 pictures)

| Class | GT boxes | solar1 P | solar2 P | solar1 R | solar2 R | solar1 AP50 | solar2 AP50 | AP50 change |
|---|---|---|---|---|---|---|---|---|
| Bird Drop | 41 | 0.143 | 0.698 | 0.049 | 0.732 | 0.038 | 0.658 | +0.620 |
| Defective | 7 | 0.055 | 0.167 | 0.571 | 0.286 | 0.074 | 0.245 | +0.171 |
| Dusty | 23 | 0.464 | 0.600 | 0.565 | 0.783 | 0.534 | 0.730 | +0.196 |
| Non Defective | 27 | 0.319 | 0.605 | 0.815 | 0.963 | 0.802 | 0.906 | +0.104 |
| Physical Damage | 8 | 0.188 | 0.364 | 0.375 | 0.500 | 0.253 | 0.443 | +0.191 |
| Snow | 34 | 0.562 | 0.771 | 0.265 | 0.794 | 0.247 | 0.824 | +0.577 |
| **Mean** | 140 | 0.288 | 0.534 | 0.440 | 0.676 | 0.325 | 0.634 | +0.310 |

## test_fault (139 pictures)

| Class | GT boxes | solar1 P | solar2 P | solar1 R | solar2 R | solar1 AP50 | solar2 AP50 | AP50 change |
|---|---|---|---|---|---|---|---|---|
| Bird Drop | 151 | 0.290 | 0.392 | 0.192 | 0.205 | 0.156 | 0.195 | +0.039 |
| Defective | 143 | 0.405 | 0.635 | 0.329 | 0.559 | 0.286 | 0.534 | +0.248 |
| Dusty | 166 | 0.327 | 0.627 | 0.205 | 0.416 | 0.181 | 0.502 | +0.321 |
| Non Defective | 63 | 0.299 | 0.689 | 0.413 | 0.667 | 0.319 | 0.751 | +0.432 |
| Physical Damage | 33 | 0.250 | 0.476 | 0.152 | 0.303 | 0.167 | 0.262 | +0.095 |
| Snow | 197 | 0.310 | 0.569 | 0.198 | 0.523 | 0.134 | 0.572 | +0.438 |
| **Mean** | 753 | 0.313 | 0.565 | 0.248 | 0.445 | 0.207 | 0.469 | +0.262 |

## test_cracks (24 pictures)

| Class | GT boxes | solar1 P | solar2 P | solar1 R | solar2 R | solar1 AP50 | solar2 AP50 | AP50 change |
|---|---|---|---|---|---|---|---|---|
| Physical Damage | 36 | 0.471 | 0.641 | 0.444 | 0.694 | 0.495 | 0.712 | +0.216 |
| **Mean** | 36 | 0.471 | 0.641 | 0.444 | 0.694 | 0.495 | 0.712 | +0.216 |

## test_birddrop (21 pictures)

| Class | GT boxes | solar1 P | solar2 P | solar1 R | solar2 R | solar1 AP50 | solar2 AP50 | AP50 change |
|---|---|---|---|---|---|---|---|---|
| Bird Drop | 159 | 1.000 | 0.672 | 0.006 | 0.566 | 0.234 | 0.567 | +0.334 |
| **Mean** | 159 | 1.000 | 0.672 | 0.006 | 0.566 | 0.234 | 0.567 | +0.334 |

## Rule check (old test set)

* mean AP50 change: -0.039 (clean part: +0.014); new test sets: +0.339
* Bird Drop -0.016, Physical Damage -0.060; worst class: Dusty -0.095
* Rule used: mean AP50 +0.02 or more on the old test AND better on new tests AND Bird Drop and Physical Damage better AND no class worse than -0.03.
* **Result: does NOT pass** (the user decides).
