# Model / setting comparison (pixel level)

Checkpoint: `PROJECT\STEEL_CRACK_AI\checkpoints\experiment3\experiment3_best.pt` — Validation 525 images (used to CHOOSE), Test 530 images (used to MEASURE).

| Setting | Values | Val IoU | Val F1 | Test IoU | Test F1 | Test precision | Test recall | Test crack pieces (pred / true) |
|---|---|---|---|---|---|---|---|---|
| Current app setting (baseline) | conf 0.25, merge gap 0 px | 0.7799 | 0.8764 | **0.7737** | **0.8724** | 0.8528 | 0.8929 | 1526 / 1922 |
| Best on Validation | conf 0.3, merge gap 3 px | 0.7838 | 0.8788 | **0.7758** | **0.8738** | 0.8593 | 0.8887 | 1412 / 1922 |

Other good settings on Validation:

| Values | Val IoU | Val F1 | Test IoU | Test F1 |
|---|---|---|---|---|
| conf 0.3, gap 3 | 0.7838 | 0.8788 | 0.7758 | 0.8738 |
| conf 0.3, gap 0 | 0.7835 | 0.8786 | 0.7756 | 0.8736 |
| conf 0.3, gap 5 | 0.7826 | 0.878 | 0.7748 | 0.8731 |
| conf 0.4, gap 3 | 0.7819 | 0.8776 | 0.7665 | 0.8678 |
| conf 0.35, gap 3 | 0.7815 | 0.8774 | 0.773 | 0.872 |
| conf 0.4, gap 0 | 0.7815 | 0.8774 | 0.7662 | 0.8676 |

Change on Test (best vs baseline): IoU +0.0021, F1 +0.0014.
**Decision: keep the current setting** (rule: use only if clearly better on Test — IoU +0.005 and F1 +0.003 or more).
