# Flips + 2-model ensemble (no training) - STEEL

A = `PROJECT/STEEL_CRACK_AI/checkpoints/experiment7/experiment7_best.pt`, B = `PROJECT\STEEL_CRACK_AI\checkpoints\experiment6\experiment6_best.pt`. Current app method = ('A', 'max', 0.25) + tiles quick fix.
Chosen on Validation (best mean F1): **('A+flipLR+flipUD', 'max', 0.4)** (val mean F1 0.7398 vs current 0.7300); best without model B: ('A+flipLR+flipUD', 'max', 0.4) (0.7398).

| Set | Current P / R / IoU / F1 | Chosen P / R / IoU / F1 | Without B P / R / IoU / F1 |
|---|---|---|---|
| val:steel_ours_val | 0.9124 / 0.8869 / **0.8173** / 0.8994 | 0.8865 / 0.9096 / **0.8147** / 0.8979 | 0.8865 / 0.9096 / **0.8147** / 0.8979 |
| val:zenodo_val | 0.9105 / 0.8164 / **0.7557** / 0.8609 | 0.8971 / 0.8246 / **0.7534** / 0.8593 | 0.8971 / 0.8246 / **0.7534** / 0.8593 |
| val:csb_tiles_val | 0.6651 / 0.7281 / **0.5328** / 0.6952 | 0.6786 / 0.7627 / **0.5603** / 0.7182 | 0.6786 / 0.7627 / **0.5603** / 0.7182 |
| val:csb_full_val | 0.4233 / 0.5149 / **0.3026** / 0.4646 | 0.4596 / 0.5109 / **0.3192** / 0.4839 | 0.4596 / 0.5109 / **0.3192** / 0.4839 |
| test:steel_ours_test | 0.8876 / 0.862 / **0.7772** / 0.8746 | 0.8698 / 0.8887 / **0.7843** / 0.8791 | 0.8698 / 0.8887 / **0.7843** / 0.8791 |
| test:zenodo_test | 0.9029 / 0.8447 / **0.7744** / 0.8729 | 0.8828 / 0.8641 / **0.7752** / 0.8733 | 0.8828 / 0.8641 / **0.7752** / 0.8733 |
| test:csb_tiles_test | 0.6665 / 0.7474 / **0.544** / 0.7046 | 0.657 / 0.7402 / **0.5339** / 0.6961 | 0.657 / 0.7402 / **0.5339** / 0.6961 |
| test:csb_full_test | 0.2698 / 0.4205 / **0.1967** / 0.3287 | 0.3178 / 0.3993 / **0.215** / 0.3539 | 0.3178 / 0.3993 / **0.215** / 0.3539 |
