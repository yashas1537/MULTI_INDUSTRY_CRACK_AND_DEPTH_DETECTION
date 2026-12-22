# Model / setting comparison (pixel level)

Checkpoint: `PROJECT\STEEL_CRACK_AI\checkpoints\protected_baseline\experiment1_best_protected.pt` — Validation 525 images (used to CHOOSE), Test 530 images (used to MEASURE).

| Setting | Values | Val IoU | Val F1 | Test IoU | Test F1 | Test precision | Test recall | Test crack pieces (pred / true) |
|---|---|---|---|---|---|---|---|---|
| Current app setting (baseline) | conf 0.25, merge gap 0 px | 0.7326 | 0.8456 | **0.7652** | **0.867** | 0.8577 | 0.8765 | 1495 / 1922 |
| Best on Validation | conf 0.15, merge gap 3 px | 0.7381 | 0.8493 | **0.7662** | **0.8676** | 0.842 | 0.8948 | 1704 / 1922 |

Other good settings on Validation:

| Values | Val IoU | Val F1 | Test IoU | Test F1 |
|---|---|---|---|---|
| conf 0.15, gap 3 | 0.7381 | 0.8493 | 0.7662 | 0.8676 |
| conf 0.15, gap 0 | 0.7379 | 0.8492 | 0.7661 | 0.8675 |
| conf 0.15, gap 5 | 0.7371 | 0.8486 | 0.7654 | 0.8671 |
| conf 0.15, gap 7 | 0.7359 | 0.8479 | 0.7646 | 0.8666 |
| conf 0.2, gap 3 | 0.735 | 0.8472 | 0.7647 | 0.8667 |
| conf 0.2, gap 0 | 0.7347 | 0.8471 | 0.7646 | 0.8666 |

Change on Test (best vs baseline): IoU +0.0010, F1 +0.0006.
**Decision: keep the current setting** (rule: use only if clearly better on Test — IoU +0.005 and F1 +0.003 or more).

## Fine-tuned model (experiment2) vs protected model — same Test images, conf 0.25, no merging

Fine-tune: 20 epochs from a COPY of the protected checkpoint, AdamW lr0 0.0002, batch 8, workers=0,
40 minutes on the RTX 3050 Ti (`pipeline\finetune_yolo.py`). Saved as
`PROJECT\STEEL_CRACK_AI\checkpoints\experiment2\experiment2_best.pt` (protected files untouched).

| Model | Val IoU | Val F1 | Test IoU | Test F1 | Test precision | Test recall |
|---|---|---|---|---|---|---|
| Protected experiment1 (used by the app) | 0.7326 | 0.8456 | 0.7652 | 0.8670 | 0.8577 | 0.8765 |
| Fine-tuned experiment2 | 0.7497 | 0.8570 | 0.7685 | 0.8691 | 0.8631 | 0.8753 |
| Change | +0.0171 | +0.0114 | +0.0033 | +0.0021 | +0.0054 | -0.0012 |

**Decision: keep the protected model in the app.** The new model is better on Validation, but on the Test
images (the fair measure) it gains only IoU +0.0033 and F1 +0.0021 — below the "clearly better" rule
(IoU +0.005 and F1 +0.003). To try it anyway, set `yolo_checkpoint` in `app\config.json` to
`PROJECT/STEEL_CRACK_AI/checkpoints/experiment2/experiment2_best.pt`.
Details: `results\model_comparison_experiment2_best.md`.

## Bigger model (experiment3, YOLO11s-seg) vs protected model — same Test images, conf 0.25, no merging

Trained 12 Dec 2026 with `pipeline\train_yolo_v3.py`: YOLO11s-seg (COCO-pretrained, ~3x larger than nano), 640 px,
batch 8, AdamW lr0 0.001, 50 epochs, ~2.6 h on the RTX 3050 Ti. Saved as
`PROJECT\STEEL_CRACK_AI\checkpoints\experiment3\experiment3_best.pt` (20.5 MB). Protected files untouched (SHA-256 MATCH).

| Model | Val IoU | Val F1 | Test IoU | Test F1 | Test precision | Test recall |
|---|---|---|---|---|---|---|
| Protected experiment1 (nano) | 0.7326 | 0.8456 | 0.7652 | 0.8670 | 0.8577 | 0.8765 |
| Experiment3 (small) | 0.7799 | 0.8764 | 0.7737 | 0.8724 | 0.8528 | 0.8929 |
| Change | +0.0473 | +0.0308 | **+0.0085** | **+0.0054** | -0.0049 | **+0.0164** |

Experiment3 passes the "clearly better" rule (Test IoU +0.005 and F1 +0.003). It finds more of the crack
pixels (recall +1.6 points) with almost the same precision. Best conf on Validation was 0.3 + 3 px gap, but on Test
that adds only IoU +0.0021 → keep conf 0.25, no merge. Details: `results\model_comparison_experiment3_best.md`.

## Experiment4 (experiment3 fine-tuned at 800 px) — 12 Dec 2026

`pipeline\train_yolo_v3.py --start experiment3_best.pt --imgsz 800 --batch 6 --epochs 20 --lr0 0.0003`, ~82 min.
Predicts at 800 px (read automatically from the checkpoint by `common.load_yolo`).
Saved as `PROJECT\STEEL_CRACK_AI\checkpoints\experiment4\experiment4_best.pt`.

| Model (Test split, 530 images) | conf | Val IoU | Test IoU | Test F1 | Test precision | Test recall |
|---|---|---|---|---|---|---|
| Protected experiment1 (nano, 640) | 0.25 | 0.7326 | 0.7652 | 0.8670 | 0.8577 | 0.8765 |
| Experiment3 (small, 640) | 0.25 | 0.7799 | 0.7737 | 0.8724 | 0.8528 | 0.8929 |
| Experiment4 (small, 800) | 0.25 | 0.8104 | 0.7762 | 0.8740 | 0.8729 | 0.8751 |
| Experiment4 (small, 800) | 0.15 | 0.8095 | **0.7800** | **0.8764** | 0.8627 | 0.8906 |

Note on fairness: on Validation, conf 0.25 and 0.15 are almost equal (IoU 0.8104 vs 0.8095). conf 0.15 is proposed
because the user's goal is to miss fewer cracks (higher recall), not because of the Test numbers.
Experiment4 + conf 0.15 vs protected: Test IoU +0.0148, F1 +0.0094, recall +1.4 pts, precision +0.5 pts.
