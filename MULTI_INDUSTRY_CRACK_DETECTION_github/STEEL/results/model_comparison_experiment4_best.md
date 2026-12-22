# Model / setting comparison (pixel level)

Checkpoint: `PROJECT\STEEL_CRACK_AI\checkpoints\experiment4\experiment4_best.pt` — Validation 525 images (used to CHOOSE), Test 530 images (used to MEASURE).

| Setting | Values | Val IoU | Val F1 | Test IoU | Test F1 | Test precision | Test recall | Test crack pieces (pred / true) |
|---|---|---|---|---|---|---|---|---|
| Current app setting (baseline) | conf 0.25, merge gap 0 px | 0.8104 | 0.8953 | **0.7762** | **0.874** | 0.8729 | 0.8751 | 1550 / 1922 |
| Best on Validation | conf 0.25, merge gap 3 px | 0.8106 | 0.8954 | **0.7763** | **0.874** | 0.8721 | 0.876 | 1480 / 1922 |

Other good settings on Validation:

| Values | Val IoU | Val F1 | Test IoU | Test F1 |
|---|---|---|---|---|
| conf 0.25, gap 3 | 0.8106 | 0.8954 | 0.7763 | 0.874 |
| conf 0.25, gap 0 | 0.8104 | 0.8953 | 0.7762 | 0.874 |
| conf 0.15, gap 3 | 0.8096 | 0.8948 | 0.78 | 0.8764 |
| conf 0.2, gap 3 | 0.8096 | 0.8948 | 0.7789 | 0.8757 |
| conf 0.15, gap 0 | 0.8095 | 0.8947 | 0.78 | 0.8764 |
| conf 0.2, gap 0 | 0.8095 | 0.8947 | 0.7788 | 0.8756 |

Change on Test (best vs baseline): IoU +0.0001, F1 +0.0000.
**Decision: keep the current setting** (rule: use only if clearly better on Test — IoU +0.005 and F1 +0.003 or more).
