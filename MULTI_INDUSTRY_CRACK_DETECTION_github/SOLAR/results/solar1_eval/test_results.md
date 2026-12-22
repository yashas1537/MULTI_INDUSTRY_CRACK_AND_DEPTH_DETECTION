# solar1 - TEST split results (328 pictures, never used for training or choosing)

Ultralytics metrics (precision/recall at Ultralytics' best-F1 point; mAP over all confidences) and our own precision / recall / F1 at the confidence chosen on Validation (0.15).

| Class | GT boxes | Precision | Recall | mAP50 | mAP50-95 | P@0.15 | R@0.15 | F1@0.15 |
|---|---|---|---|---|---|---|---|---|
| Bird Drop | 190 | 0.492 | 0.347 | 0.332 | 0.148 | 0.545 | 0.416 | 0.472 |
| Defective | 207 | 0.520 | 0.716 | 0.629 | 0.471 | 0.434 | 0.725 | 0.542 |
| Dusty | 271 | 0.491 | 0.537 | 0.467 | 0.326 | 0.433 | 0.572 | 0.493 |
| Non Defective | 413 | 0.445 | 0.608 | 0.476 | 0.305 | 0.438 | 0.622 | 0.514 |
| Physical Damage | 345 | 0.639 | 0.614 | 0.658 | 0.355 | 0.667 | 0.632 | 0.649 |
| Snow | 179 | 0.511 | 0.480 | 0.418 | 0.198 | 0.503 | 0.553 | 0.527 |
| **All** | 1605 | 0.516 | 0.551 | 0.497 | 0.301 | 0.503 | 0.587 | 0.533 |

Confusion matrix: `ultralytics_test/confusion_matrix_normalized.png` (and `confusion_matrix.png`).
