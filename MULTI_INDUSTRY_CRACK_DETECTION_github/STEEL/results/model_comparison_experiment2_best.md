# Model / setting comparison (pixel level)

Checkpoint: `PROJECT\STEEL_CRACK_AI\checkpoints\experiment2\experiment2_best.pt` — Validation 525 images (used to CHOOSE), Test 530 images (used to MEASURE).

| Setting | Values | Val IoU | Val F1 | Test IoU | Test F1 | Test precision | Test recall | Test crack pieces (pred / true) |
|---|---|---|---|---|---|---|---|---|
| Current app setting (baseline) | conf 0.25, merge gap 0 px | 0.7497 | 0.857 | **0.7685** | **0.8691** | 0.8631 | 0.8753 | 1475 / 1922 |
| Best on Validation | conf 0.25, merge gap 3 px | 0.7499 | 0.8571 | **0.7687** | **0.8693** | 0.8624 | 0.8762 | 1419 / 1922 |

Other good settings on Validation:

| Values | Val IoU | Val F1 | Test IoU | Test F1 |
|---|---|---|---|---|
| conf 0.25, gap 3 | 0.7499 | 0.8571 | 0.7687 | 0.8693 |
| conf 0.25, gap 0 | 0.7497 | 0.857 | 0.7685 | 0.8691 |
| conf 0.2, gap 3 | 0.7491 | 0.8566 | 0.7683 | 0.869 |
| conf 0.2, gap 0 | 0.749 | 0.8565 | 0.7681 | 0.8688 |
| conf 0.25, gap 5 | 0.749 | 0.8565 | 0.768 | 0.8688 |
| conf 0.2, gap 5 | 0.7481 | 0.8559 | 0.7674 | 0.8684 |

Change on Test (best vs baseline): IoU +0.0002, F1 +0.0002.
**Decision: keep the current setting** (rule: use only if clearly better on Test — IoU +0.005 and F1 +0.003 or more).
