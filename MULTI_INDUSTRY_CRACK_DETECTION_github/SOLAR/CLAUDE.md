# SOLAR_CRACK_AI — progress notes (third sector, next to STEEL and CONCRETE)

**Started:** 14 Dec 2026. Folder `D:\MULTI_INDUSTRY_CRACK_DETECTION\SOLAR` (same layout as CONCRETE).
Study / non-commercial use only. Free local tools only. No U-Net. Never change STEEL or CONCRETE models,
settings or data. Never touch protected checkpoints. Delete nothing without a list + the user's YES.

## 1. Dataset (the user's own) — Roboflow EXCEPTION
- `models_data\datasets\user_solar_download\Solar Panel Dataset - 6rainstorm.v1i.yolov11.zip` — COPY of the user's
  Downloads file (Downloads copy left alone). 156,889,680 B, SHA-256
  `090ED4EF00AB5DBE5656FD8A983D1AD9A059DFF6DF621A27C7925257519B1753` (identical to the source). Roboflow workspace
  "6rianstorm", CC BY 4.0. **The user provided this one themselves, so it may be used. Still NO other Roboflow data.**
- 2,188 pictures 640×640 (stretched), 6 classes: Bird Drop, Defective, Dusty, Non Defective, Physical Damage, Snow.
  9,846 boxes + 234 polygons (polygons → boxes). 2 train pictures without labels.
- What the classes really show (looked at examples, `results\data_check\class_examples.png`):
  **Defective** = box around a WHOLE panel / whole picture that looks faulty (broken, stained, covered, discoloured;
  median box 26 % of the picture) — it does not say what the fault is. **Physical Damage** = smaller boxes on impact
  points: shattered / star-cracked glass (hail, impact), cell cracks, burn marks (some EL-like grey close-ups).
  **Non Defective** = healthy panels (some label noise). No thermal hot-spot pictures. Some mosaics.
- ~30 % of the original valid/test pictures were near-duplicates of train pictures → **re-split**
  (`pipeline\make_solar_dataset.py`): 256-bit dHash, union-find at ≤ 20 bits → 1,615 groups, 70/15/15 by group
  (rare classes balanced first) → train 1,531 / val 329 / test 328 pictures (groups 1,010 / 302 / 303);
  0 train pictures within 20 bits of val/test. Output `models_data\yolo_solar\` (hard links) + `split_report.json`.

## 2. Extra solar data search (Phase 2) — nothing added
No free RGB solar dataset with crack MASKS and a clear licence was found → **no solar_seg1**. Checked: MultiSolSegment
(Sandia, EL masks, licence not stated, download 404), LBNL EL crack benchmark (licence not stated), BenchmarkELimages
(no licence), ELPV (EL cells, CC BY-NC-SA, class only), RaptorMaps InfraredSolarModules (IR 24×40, MIT, class only),
Zenodo 20860870 (IR crops, CC BY 4.0, class only), PVF-10 (no licence found), DTU drone IR (page 403), RGB sets
(SolarFCD, Melbourne soiling, arXiv 2509.05348: no clear dataset licence). Thermal/EL class-only sets were offered,
not downloaded (different camera type, no boxes).

## 3. App (port 7880)
- `.venv` = robocopy of CONCRETE\.venv (pyvenv.cfg edited). Use `python -m ...` (copied console .exe files may point
  to CONCRETE). `models\` = robocopy of CONCRETE\models: 41 files, all SHA-256 identical (depth_pro.pt 3EB35CA6…C0CE).
  `HF_HUB_OFFLINE=1` set in `pipeline\common.py` (all models local).
- Data `SOLAR\app_data` (DB `solar_defect_app.db`, reports `SOL-<date>-<time>-XXXX`).
- New code: `app\solar_detect.py` (boxes, 6 classes, colours, meanings), `app\solar_depth.py` (Depth Pro distance
  only inside boxes, rough box size cm, panel tilt by plane fit — "reliable" only if plane RMS < 2 % of distance and
  box ≥ 4 % of picture, never for exactly 640×640 pictures; per-class "is depth useful" text), `app\severity.py`
  (class levels), `app\analysis.py` (solar prompts, `tidy_causes` keeps ≤ 2 cause lines per type), `app\report.py`,
  `app\fact_rules.json` (8 solar rules), `app\calibrate_severity.py`, `app\make_test_inputs.py`,
  `app\test_app_flow.py`, `pipeline\eval_solar.py`, `pipeline\before_after_sheet.py`, `pipeline\run_pipeline.py`
  (CLI wrapper around analysis.analyse). `app\measure.py`, `app\depth_view.py` = unused copies from CONCRETE.
- Launcher: `launcher.py` (top level) got a third button SOLAR (7880); starting any app stops all others
  (backup `launcher.py.before_solar_2026-12-14`).

## 4. Model solar1 (YOLO11s DETECTION from yolo11s.pt COCO)
- `pipeline\train_yolo_v3.py --name solar1 --start models_data\pretrained\yolo11s.pt --imgsz 640 --batch 8 --epochs 80
  --patience 25` (AdamW lr0 0.001, cos, flipud 0.5, degrees 10, workers 0). Batch 16 needed 4.35 GB GPU → batch 8.
  14 Dec 18:00–18:58, 80 epochs (0.99 h), on charger.
- `PROJECT\SOLAR_CRACK_AI\checkpoints\solar1\solar1_best.pt` SHA-256
  `FDE59D7593467DE30985BB1B46320BBD142F42E730804814A8797D699ABA6F8E`. yolo11s.pt SHA-256 85A76FE8…D502D5.
- Confidence chosen on Validation (best mean F1): **0.15** (`results\solar1_eval\confidence_choice.md`).
- **Test (328 pictures)**: mAP50 0.497, mAP50-95 0.301, P 0.516, R 0.551 (Ultralytics); at conf 0.15 mean P 0.503 /
  R 0.587 / F1 0.533. Per class mAP50: Physical Damage 0.658, Defective 0.629, Non Defective 0.476, Dusty 0.467,
  Snow 0.418, Bird Drop 0.332. Confusion matrix: classes rarely mixed; main errors = missed boxes (Bird Drop 18 %)
  and extra boxes on background (Physical Damage 26 %). `results\solar1_eval\` (test_results.md, metrics_test.json,
  ultralytics_test\confusion_matrix*.png, examples_test.jpg).
- **Found 14 Dec 2026 (solar2 work):** solar1's training data had flipped / rotated copies of **99 of the 328 test pictures**
  (my solar1 split checked only unflipped pictures). So solar1's full-328 Test score is TOO HIGH. The FAIR test is the
  CLEAN part: 229 pictures without such a copy (`models_data\yolo_solar2_clean\test_old_clean.txt`). The 254 solar1 train
  pictures that are such copies are left out of solar2 / solar3 training. Model choice now uses clean-229 + new test sets.

## 5. Severity / fact-check / RAG
- Severity (`app\severity_rules.json`, solar-1.0): Physical Damage High→Critical if ≥ 48.8 % of picture; Defective
  Medium→High ≥ 98.1 %; Dusty Low→Medium ≥ 74.3 %; Bird Drop Low→Medium ≥ 37.7 %; Snow Low→Medium ≥ 49.0 %;
  thresholds = 75th percentile on Validation ground truth. Test: model level = ground-truth level in 76.2 %, within
  one level 97.3 % (`results\solar1_eval\severity_calibration.md`).
- Fact-check: no crack depth, no power-loss number without a cited source, no hot spots / micro-cracks from a normal
  photo, no mm from photo, no "safe / no action needed" verdict, cause as possibility, electrical-safety note.
- RAG (`rag_documents\`, index `results\rag\index`, 978 passages): IEA-PVPS T13-01:2014 Review of Failures of PV
  Modules; T13-10:2018 Review on IR and EL Imaging; T13-21:2022 Soiling Losses (free downloads, study use);
  Wikipedia (CC BY-SA 4.0): Solar panel, Photovoltaic module, Photovoltaic system, Solar cell, Soiling (solar
  energy), Potential-induced degradation. NREL O&M Best Practices (73822) could NOT be downloaded (nrel.gov does not
  resolve on this laptop) — not included.

## 6. Tests (14 Dec 2026)
- `app\test_app_flow.py` against the running SOLAR app: **46 passed / 0 failed** (`results\app_tests\test_results.md`);
  ~80–90 s per photo (Full mode), 9 s no-defect photo, 123 s for the 18 s video. Test reports SOL-20261214-1900…-1910 in
  the app DB (PENDING/VERIFIED test reports, like the other apps).
- Before/after sheet `results\app_tests\before_after_6_solar.jpg`: physical damage → Critical (correct), healthy panel →
  no defect (correct), snow found (many small boxes); impact holes called "Bird Drop", broken/delaminated glass called
  "Dusty", bird-drop streaks called Defective/Dusty (bird drops missed).
- Mistake + fix: a relative path in PowerShell (.NET) changed `E:\STEEL_CRACK_AI\app\config.json` (the old pendrive
  copy) "yolo_confidence" 0.25→0.15 at 18:59; reverted at once (only that line). D: STEEL/CONCRETE not touched.

## 7. Known limitations (solar)
Boxes, not exact shapes (98 % box labels); pictures stretched to 640×640; "Defective" = whole-panel label without a
fault type; Bird Drop is the weakest class; hidden faults (micro-cracks, hot spots) need EL / thermal cameras; no
exact power loss from a photo; panel tilt rarely reliable (never on 640×640 pictures); Depth Pro = camera distance,
not crack depth; small model + small dataset (2,188 pictures, some label noise); RAG has no NREL document.

## 8. Backup
- `STEEL\BACKUPS\SOLAR_FULL_BACKUP_2026-12-14.zip` (`app\final_backup.py`): 261 files, 144.1 MB, integrity OK, SHA-256
  `D6F68BA813A8F5802BB4BCA3657104DEF30231A0AE797E0C8EBAC8D49C53E723`. Leaves out .venv, models\, the user's solar zip and
  the converted dataset. Protected checkpoints re-checked: MATCH. USER_GUIDE.docx/.pdf rebuilt (old copies in `docs\`).

## 9. Status
- **SOLAR ACCEPTED by the user on 14 Dec 2026** (solar1, confidence 0.15). After acceptance, with the user's YES, the 2 unused
  copies `app\measure.py` and `app\depth_view.py` were deleted (nothing else).
- **Future work (SOLAR):** more solar data with exact crack shapes (masks), better bird-drop data, EL / thermal camera support.

## 10. solar2 / solar3 (14 Dec 2026) - FINAL: SOLAR APP = solar2 @ conf 0.20 (user OK)
- Roboflow rule (user): Roboflow allowed for SOLAR only, licence CC BY 4.0 or Public Domain (checked in each zip's
  README.dataset.txt). Zips in `models_data\datasets\roboflow_new_download\` (all CC BY 4.0); extracts `<short>_extract`.
- `pipeline\extract_new_solar.py`, `pipeline\make_solar2_dataset.py` -> `models_data\yolo_solar2_clean\` (lists train.txt,
  val.txt, test_old.txt, test_old_clean.txt, test_<set>.txt; data.yaml, data_solar3.yaml). dHash <= 20 incl. 5 flips/
  rotations + same Roboflow source name; new pictures near ANY solar1 val/test dropped; 0 leaks after.
  "Detection for defects" train part = uploaded 4-tile mosaics -> NOT used (only its 1,400 single photos). pv_faults
  = all copies of the user's set. Electrical Damage 28 boxes (< 300) -> Defective. First build with mosaics
  (`models_data\yolo_solar2`, hard links only) is unused; my first solar2 run on it was stopped after a few minutes.
- Found: solar1 train had flipped/rotated copies of 99 of the 328 test pictures -> its full-328 score is too high;
  fair test = clean 229. The 254 such solar1 train pictures are left out of solar2/solar3 training.
- solar2: from solar1 copy, 40 epochs, lr0 0.0005, Bird Drop/Snow listed twice (20:23-22:00). SHA-256 B471A4DD...9C64.
- solar3: from solar2 copy, solar1 train listed once more, 15 epochs, lr0 0.0002 (22:02-22:48). SHA-256 D13AEE5F...3FC5.
- Compare (`pipeline\compare_models.py`, own code IoU 0.5; results `results\compare_solar3\`). mAP50:
  decision set (clean 229 + all new 324) solar1 0.313 / solar2 **0.528** / solar3 0.512; clean old 0.497 / 0.512 / 0.491;
  all new 0.207 / 0.547 / 0.537; full old 328 0.520 / 0.481 / 0.465 (unfair). User chose solar2 (best on decision set).
- Config backup `app\config.before_solar2_2026-12-14.json`; severity re-check (`app\recheck_severity_solar2.py`,
  `results\compare_solar3\severity_recheck_solar2.md`): current rules kept (Val agreement 76.2 % vs 71.2 %).
  Rules backup `app\severity_rules.before_solar2_2026-12-14.json` (identical, rules unchanged).
- Seen in all models: broken/delaminated glass -> "Dusty", impact holes -> "Bird Drop".

## 11. Final backups (14 Dec 2026)
- `STEEL\BACKUPS\SOLAR_FULL_BACKUP_FINAL_2026-12-14.zip` 447 files, 275.1 MB, integrity OK, SHA-256 `E956AFD526C2A31F908A29A0934F4B9394A9E8EFB414DFAACA721F54662992D1`.
- `STEEL\BACKUPS\DOCS_FINAL_2026-12-14.zip` 11 files, integrity OK, SHA-256 `9692DD7E2315115018A216138C2472E0659AF16B986D384E8A0B5A0CF9514B09` (contains this file as it was just before this line was added).

### Cleanup 16 Dec 2026 (user's YES)
- Full list: `..\CLEANUP_LOG_2026-12-16.md` (645 items, D: free 103.8 -> 106.4 GB). All models/checkpoints, BACKUPS, raw downloads,
  app reports/DBs kept. Deleted: SOLAR `yolo11.zip` (copy of v9), second 6rainstorm zip copy, unused `yolo_solar2` + `dfs_extract\train`,
  `pvfaults_extract`, `runs\t_solar2`; CONCRETE + SOLAR `app_data\tmp` contents; 13 `__pycache__`; old `SOLAR\docs\USER_GUIDE.before_solar_*`;
  10 same-content copies in `STEEL\restored_from_backups` (originals in `STEEL\PROJECT`); 9 empty `app_run_log*.txt`.
  STEEL `app_data\tmp` NOT emptied (the user's STEEL app was running on 7860).
- New documents (top level): `USER_MANUAL.*` (full manual), `WORK_RECORD.*` (dated record; add an entry after every job),
  `USER_GUIDE.*` shortened to a 2-page quick start (old version: `SOLAR\docs\USER_GUIDE.before_manual_2026-12-16.*`).
- Rule from the user: always full `D:\MULTI_INDUSTRY_CRACK_DETECTION` paths; never change anything on E:.
- `STEEL\BACKUPS\DOCS_FINAL_2_2026-12-17.zip`: 54 files, 22.7 MB, integrity OK, SHA-256 `BBD407438CFFAA15146AC4404B9509E82772CE9EF7700580D3966632714C4615` (README, RESOURCES, USER_GUIDE/USER_MANUAL/WORK_RECORD/PROJECT_SUMMARY ×3, cleanup log, 3 CLAUDE.md, 36 manual screenshots; made before this line was added).
