# Backup inventory (Step 0)

All zips were only read; nothing in BACKUPS was changed. Copies are in `restored_from_backups\`.

| Zip file | What is inside | Useful for which part | Will use |
|---|---|---|---|
| STEEL_CRACK_AI_DATASET_BACKUP.zip | Dataset images/masks/edges (already restored and verified) | - | no (skipped) |
| STEEL_CRACK_AI_NOTEBOOK_RECOVERY (1).zip | 3 files (.csv, .ipynb, .txt). `Untitled1 (1).ipynb` (54 MB) not copied - same file already in PROJECT. Copied 2 new file(s): `STEEL_CRACK_AI_notebook_cell_index.csv`, `STEEL_CRACK_AI_RECOVERY_README.txt` | - | yes |
| STEEL_CRACK_AI_NOTEBOOK_RECOVERY.zip | Identical copy of STEEL_CRACK_AI_NOTEBOOK_RECOVERY (1).zip | - | no (duplicate) |
| STEEL_CRACK_AI_PROGRESS_BACKUP.zip | 9 files (.csv, .json, .npy, .png). Copied 9 new file(s): `config/validated_project_configuration.json`, `outputs/validation_evaluation/full_validation_threshold_comparison.csv`, `outputs/validation_evaluation/threshold_comparison.csv`, `outputs/validation_evaluation/six_difficult_validation_images.png`, `outputs/validation_evaluation/full_validation_pixel_metrics.csv`, `outputs/combined_visual_inspection/combined_inspection_000001.png`, `outputs/depth_estimation/first_visual_test/000001_depth_metres.npy`, `outputs/depth_estimation/first_visual_test/000001_depth_preview.png`, `progress_manifest.json` | Part 2 (earlier depth result), Part 1 (validation metrics) | yes |
| STEEL_CRACK_AI_PROJECT_FILES_BACKUP.zip | 43 files ((no ext), .csv, .jpg, .json, .md, .npy, .png, .py, .sh, .toml, .txt). Depth Pro source code (same as PROJECT copy). Copied 9 new file(s): `STEEL_CRACK_AI/README_RECOVERY.txt`, `STEEL_CRACK_AI/backup_manifest.json`, `STEEL_CRACK_AI/recovery_records/config/exp1_640_backup_experiment1_config.json`, `STEEL_CRACK_AI/recovery_records/config/experiment1_config.json`, `STEEL_CRACK_AI/recovery_records/test/independent_test_metrics.csv`, `STEEL_CRACK_AI/recovery_records/test/independent_test_metrics.json`, `STEEL_CRACK_AI/recovery_records/training/backup_results.csv`, `STEEL_CRACK_AI/recovery_records/training/results.csv`, `STEEL_CRACK_AI/recovery_records/validation/pixel_validation_threshold_comparison.csv` | Part 1 (earlier test metrics), Part 2 | yes |
| STEEL_CRACK_AI_RECOVERY_PACKAGE (1).zip | 50 files ((no ext), .csv, .ipynb, .jpg, .json, .md, .npy, .png, .pt, .py, .sh, .toml, .txt). Depth Pro source code (same as PROJECT copy). `STEEL_CRACK_AI/checkpoints/protected_baseline/experiment1_best_protected.pt` = identical to experiment1_best_protected.pt `STEEL_CRACK_AI/checkpoints/protected_baseline/experiment1_last_protected.pt` = identical to experiment1_last_protected.pt. Copied 1 new file(s): `RECOVERY_PACKAGE_MANIFEST.json` | Parts 1-4 (superset; manifests) | yes |
| STEEL_CRACK_AI_TODAY_BACKUP.zip | 47 files ((no ext), .csv, .jpg, .json, .md, .npy, .png, .pt, .py, .sh, .toml, .txt). Depth Pro source code (same as PROJECT copy). `STEEL_CRACK_AI/checkpoints/protected_baseline/experiment1_last_protected.pt` = identical to experiment1_last_protected.pt `STEEL_CRACK_AI/checkpoints/protected_baseline/experiment1_best_protected.pt` = identical to experiment1_best_protected.pt. Copied 1 new file(s): `RECOVERY_MANIFEST.json` | Records only | yes |
| STEEL_CRACK_AI_UPDATED_BACKUP.zip | 49 files ((no ext), .csv, .jpg, .json, .md, .npy, .png, .pt, .py, .sh, .toml, .txt). Depth Pro source code (same as PROJECT copy). `STEEL_CRACK_AI/checkpoints/protected_baseline/experiment1_last_protected.pt` = identical to experiment1_last_protected.pt `STEEL_CRACK_AI/checkpoints/protected_baseline/experiment1_best_protected.pt` = identical to experiment1_best_protected.pt. Copied 4 new file(s): `STEEL_CRACK_AI/progress_manifest.json`, `STEEL_CRACK_AI/outputs/recovery_yolo_inference/test_000001/000001.jpg`, `STEEL_CRACK_AI/outputs/recovery_yolo_inference/test_000001/labels/000001.txt`, `RECOVERY_STATUS.json` | Part 1 (earlier YOLO inference on test 000001) | yes |
| STEEL_CRACK_AI_YOLO_BACKUP.zip | 3 files (.json, .pt). `weights/best.pt` = identical to experiment1_best_protected.pt `weights/last.pt` = identical to experiment1_last_protected.pt. Copied 1 new file(s): `recovery_manifest.json` | Check of YOLO weights only | yes |

## Key findings

- **No RAG documents, vector indexes (faiss/chroma/pkl/sqlite) or Qwen model files are inside any zip.**
- **YOLO weights in every zip are byte-identical (CRC) to the protected checkpoints.**
- The notebook `PROJECT\recovery_notebook\Untitled1 (1).ipynb` (374 cells, same as in the NOTEBOOK_RECOVERY zip) records the earlier work, which is reused:
  - **VLM:** `Qwen/Qwen2.5-VL-3B-Instruct` on a Colab T4; cautious "do not invent measurements / do not assign pass-fail" prompt (cell 89) -> reused in Part 3.
  - **RAG:** 3 short source-attributed notes (ISO 17637, ASTM E709, ASTM E165; cell 79) + 3 free public PDFs (cell 233):
    IAEA TCS-26 "Non-destructive Testing", HSE "Best Practice for the Procurement of NDT", BIS "Non-Destructive Testing of Metals".
    Embedding model `intfloat/e5-small-v2`, chunks of 220 words with 40-word overlap, 230 chunks in SQLite -> reused in Part 4.
  - **Depth:** Depth Pro crack-vs-surroundings comparison using a 31x31 ring around the crack, median difference and robust z-score (cell 203) -> reused in Part 2.
    Earlier result (validation image 000001): crack median 1.8750 m vs surroundings 1.8723 m (difference 2.7 mm, z = 0.07, i.e. no meaningful difference).
- Earlier independent Test-split pixel metrics (conf 0.15): IoU 0.766, F1 0.868 - matches Part 1 (IoU 0.765, F1 0.867 at conf 0.25).
