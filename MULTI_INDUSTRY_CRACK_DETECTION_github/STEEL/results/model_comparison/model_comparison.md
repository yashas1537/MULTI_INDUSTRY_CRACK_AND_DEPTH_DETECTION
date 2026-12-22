# Model comparison - steel and concrete (pixel level)

Date: 2026-12-13 18:25. Time: 1377 s. Metric: TP/FP/FN summed over all pixels of each set (same as STEEL eval_domains.py). Concrete confidence chosen on concrete Validation + Özgenel Validation (best F1 among [0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5]); concrete Test sets never used for choosing. Steel sets at conf 0.25 (steel app).

Images: steel_ours 530, steel_zenodo 1865, steel_csb 280, concrete_val 690, ozgenel_val 810, concrete_test 617, ozgenel_test 628

## Concrete Test - CrackSeg9k concrete walls (concrete_test)

| Model | conf (from Val) | Precision | Recall | IoU | F1 | IoU at 0.25 | F1 at 0.25 |
|---|---|---|---|---|---|---|---|
| steel_protected | 0.1 | 0.4575 | 0.3899 | 0.2667 | 0.421 | 0.2706 | 0.426 |
| steel_exp4 | 0.05 | 0.4109 | 0.3873 | 0.249 | 0.3988 | 0.2616 | 0.4148 |
| steel_exp6 | 0.05 | 0.5142 | 0.2874 | 0.226 | 0.3687 | 0.2082 | 0.3446 |
| concrete1 | 0.05 | 0.5642 | 0.7016 | 0.455 | 0.6254 | 0.349 | 0.5174 |
| concrete2 | 0.05 | 0.5354 | 0.6778 | 0.4268 | 0.5983 | 0.3597 | 0.5291 |

## Concrete Test - Özgenel concrete photos (ozgenel_test)

| Model | conf (from Val) | Precision | Recall | IoU | F1 | IoU at 0.25 | F1 at 0.25 |
|---|---|---|---|---|---|---|---|
| steel_protected | 0.1 | 0.8615 | 0.4585 | 0.4271 | 0.5985 | 0.3736 | 0.544 |
| steel_exp4 | 0.05 | 0.8078 | 0.3528 | 0.3255 | 0.4911 | 0.2872 | 0.4463 |
| steel_exp6 | 0.05 | 0.9199 | 0.4996 | 0.4788 | 0.6475 | 0.4364 | 0.6077 |
| concrete1 | 0.05 | 0.6872 | 0.5978 | 0.4699 | 0.6394 | 0.4289 | 0.6003 |
| concrete2 | 0.05 | 0.8849 | 0.8384 | 0.756 | 0.861 | 0.7548 | 0.8602 |


## Steel test sets (conf 0.25)

| Model | steel_ours P | steel_ours R | steel_ours IoU | steel_ours F1 | steel_zenodo P | steel_zenodo R | steel_zenodo IoU | steel_zenodo F1 | steel_csb P | steel_csb R | steel_csb IoU | steel_csb F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steel_protected | 0.8577 | 0.8765 | 0.7652 | 0.867 | 0.4058 | 0.132 | 0.1106 | 0.1992 | 0.5287 | 0.5334 | 0.3615 | 0.531 |
| steel_exp4 | 0.8729 | 0.8751 | 0.7762 | 0.874 | 0.371 | 0.2724 | 0.1864 | 0.3142 | 0.5504 | 0.5181 | 0.364 | 0.5338 |
| steel_exp6 | 0.8807 | 0.8713 | 0.7793 | 0.8759 | 0.8991 | 0.8498 | 0.7758 | 0.8737 | 0.6328 | 0.7372 | 0.5163 | 0.681 |
| concrete1 | 0.4601 | 0.3257 | 0.2357 | 0.3814 | 0.5046 | 0.1199 | 0.1073 | 0.1938 | 0.4385 | 0.1697 | 0.1394 | 0.2447 |
| concrete2 | 0.1531 | 0.5974 | 0.1388 | 0.2437 | 0.0666 | 0.1754 | 0.0507 | 0.0966 | 0.0928 | 0.4211 | 0.0823 | 0.1521 |

Checkpoints: steel_protected = STEEL\PROJECT\STEEL_CRACK_AI\checkpoints\protected_baseline\experiment1_best_protected.pt (640 px); steel_exp4 = STEEL\PROJECT\STEEL_CRACK_AI\checkpoints\experiment4\experiment4_best.pt (800 px); steel_exp6 = STEEL\PROJECT\STEEL_CRACK_AI\checkpoints\experiment6\experiment6_best.pt (800 px); concrete1 = CONCRETE\PROJECT\CONCRETE_CRACK_AI\checkpoints\concrete1\concrete1_best.pt (800 px); concrete2 = CONCRETE\PROJECT\CONCRETE_CRACK_AI\checkpoints\concrete2\concrete2_best.pt (800 px)

Example pictures: examples\ (green = ground truth, red = model).
