# CONCRETE_CRACK_AI — progress and recovery notes

**Folder:** `D:\MULTI_INDUSTRY_CRACK_DETECTION\CONCRETE` (sister project: `..\STEEL`, which has its own CLAUDE.md).
**Started:** 13 Dec 2026. Works ON ITS OWN: own `.venv`, own `models\` (copies), own data, reports and database.
Study/research use only (non-commercial).

## 1. Rules (from the user — keep them)
- Simple English for the user. Free, local tools only. 4 GB GPU (RTX 3050 Ti). Warn at once if the laptop is on battery.
- Never invent results: every number comes from a real evaluation. Choose settings on Validation, measure on Test.
- Delete nothing without showing the list and getting the user's YES. Stop and show the model comparison table before
  putting any model into the app.
- Do NOT use from the old concrete zip: the simulated "dark pixel" detection / `Math.random`, the hard-coded mm depth,
  the synthetic sample images as test data, file-name triage, the fake reviewer. See `original_zip_files\README_NOT_USED.md`.
- Depth Pro = camera-to-surface distance, NOT crack depth into the concrete.
- No U-Net. Never change the STEEL protected checkpoints or experiment2–6 (here only a COPY of experiment6 is used).

## 2. Layout
- `app\` Gradio app (port **7870**), `pipeline\` (common, rag_module, vlm_module, run_pipeline, make_concrete_dataset,
  train_yolo_v3, compare_materials, fetch_wiki_docs, make_qwen_shards, text_utils).
- `PROJECT\CONCRETE_CRACK_AI\checkpoints\<name>\<name>_best.pt` (+ `_info.json`); Depth Pro source in `PROJECT\...\models\depth`.
- `models\` = own copies: Qwen3-VL-2B sharded, `depth_pro.pt` (SHA 3EB35CA6…), `hf_cache\` (e5-small-v2). Verified SHA-256.
- `models_data\` = `pretrained\` (yolo11s-seg.pt, `steel_experiment6_best.pt` COPY SHA F19DAD3C…), `datasets\`
  (CrackSeg9k zips, MD5 OK), `yolo_concrete\` (train/val/test, portable data.yaml without `path:`), `runs\`.
- `app_data\` = reports + `concrete_crack_app.db`. `results\` (rag, app, model_comparison, app_tests).
- `rag_documents\` + `results\rag\sources.md`. `original_zip_files\` = the user's old zip, NOT USED (see its README).

## 3. Dataset (CrackSeg9k, CC0 1.0, Harvard Dataverse doi:10.7910/DVN/EGIEBY)
- `pipeline\make_concrete_dataset.py crackseg9k`: USES Rissbilder (concrete walls), Volker (concrete walls), noncrack
  (crack-free concrete walls). NOT USED: CRACK500/GAPS (roads), CFD, CrackTree, DeepCrack (mixed asphalt), Ceramic, masonry.
- Split 70/15/15 BY SOURCE PHOTO (seeded); dHash near-duplicates (≤3 bits) of train removed from val/test (72 dropped).
  Train 3,195 / Val 690 / Test 617 images (237 / 53 / 52 photos; 0 photo overlap). Same mask→polygon code as steel.
- Rissbilder masks are dotted/fragmented (median 10 polygons per image) → instance mAP is naturally low; decisions use
  PIXEL precision/recall/IoU/F1.
- Özgenel (Mendeley 10.17632/jwsn7tfbrp.1, CC BY 4.0): automatic download blocked (403) → the user must download
  `concreteCrackSegmentationDataset.rar` by hand into `models_data\datasets\ozgenel_download\` (745,914,150 bytes,
  sha256 1b8458ab…6b2). Then add an `ozgenel` converter (split by photo) and retrain. S2DS skipped (user choice).

## 4. Training
- `pipeline\train_yolo_v3.py --name concrete1 --start models_data\pretrained\steel_experiment6_best.pt --imgsz 800
  --batch 6 --epochs 40` (AdamW lr0 0.0005, workers=0, patience 15, cos_lr). Started 13 Dec ~13:20, ~3.4 min/epoch.
  Log `models_data\runs\concrete1_log.txt`. Epoch-5 check (150 Val images, CPU): pixel IoU 0.366 at conf 0.10 vs 0.231
  for the steel start model.
- Comparison: `pipeline\compare_materials.py --models name=path ...` (all steel sets + concrete val/test; conf chosen on
  concrete Val; 5 side-by-side examples per material) → `results\model_comparison\`.

## 5. App (copied from STEEL and adapted)
- `config.json`: port 7870, `data_dir` app_data, `yolo_checkpoint` = concrete model (placeholder until the user OKs the table).
- Concrete prompts in `analysis.py` (causes: plastic/drying shrinkage, settlement, thermal movement, overload,
  reinforcement corrosion, ASR, freeze-thaw; every cause "possible - needs expert confirmation").
- RAG: 4 PDFs (USACE EM 1110-2-2002, USBR Guide to Concrete Repair, FEMA 306, FHWA BIRM Vol 1 concrete pages only via
  `PAGE_FILTER`) + 4 Wikipedia + project summary notes → 2,322 chunks, index `results\rag\index\`.
- `fact_rules.json` (concrete): PHOTO_NO_DEPTH, NO_DEPTH_NUMBER, NO_MM_FROM_PHOTO, NO_FITNESS_VERDICT,
  CAUSE_STATED_AS_FACT, NO_REBAR_FROM_PHOTO, EPOXY_ACTIVE_CRACK, WIDTH_LIMIT_FROM_PHOTO (tested).
- Reviewer triage flags (Review tab, `app.TRIAGE_FLAGS`): spalling / rust stains → ≥Medium; exposed reinforcement /
  displacement → ≥High; crushing / immediate hazard → ≥Critical. Only RAISE the final severity; stored in human record + report.
- Crack-density heatmap (`analysis.density_heatmap`, from the real YOLO mask) → `item{k}_density.png`, gallery + report.
- `calibrate_severity.py --split val` chooses thresholds; `--split test` only reports shares.
- `make_test_inputs.py` → real concrete Test photos (2 Rissbilder, 1 Volker as .jpg, 1 crack-free wall, 18 s video).
  `test_app_flow.py` (port 7870) incl. triage-flag and heatmap checks. `app_backup.py` → `BACKUPS\CONCRETE_CRACK_AI_APP_BACKUP_<date>.zip`.

## 6. Concrete rounds 2-4 + app switch (13-14 Dec 2026)

All datasets, models, software, RAG documents, licences and checksums: `RESOURCES.md` (same file at top level and in STEEL).
- **concrete2** (concrete1 + Özgenel tiles, 20 epochs, SHA 19F69AE8…) = concrete app 13-14 Dec (conf 0.05).
- **Quick fix** (`pipeline\multiscale.py`, `pipeline\multiscale_eval.py [--model] [--out]`, same code as STEEL): whole photo +
  tiles for photos with short side ≥ 1000 px, extra conf 0.4. Was ON with concrete2 (14 Dec 03:18).
- New data (14 Dec): DeepCrack (non-commercial research), SUT-Crack (CC BY 4.0) → `pipeline\make_bigcrack_concrete.py`
  (`models_data\bigcrack_tiles`, `newcon_eval\{deepcrack,sut_full}`, `yolo_bigcrack.yaml`). Checked with
  `pipeline\check_new_concrete.py`. CRACK500 bundle = SKIPPED (no licence). `big_crack_examples\concrete` = TEST ONLY.
- **concrete3** (from concrete2, 15 epochs, SHA 24F9AEF4…): DeepCrack 0.474 → 0.670 IoU but CrackSeg9k 0.427 → 0.404 → not used.
- DamSegment, RC1841, MDMCS (all CC BY 4.0, Mendeley; downloaded by the user in the browser, SHA-256 matched official):
  checked by `pipeline\check_mendeley_concrete.py` (`models_data\mendeley_check.json`, `results\new_data_check\`),
  converted by `pipeline\make_mendeley_concrete.py` (crack class only; RC1841: no 227×227 crops, no near-duplicates of
  existing data / other new sets / val-test, no crack label > 30 % of the picture) → `models_data\mendeley_tiles`,
  `newcon_eval\{damsegment,mdmcs,rc1841}`, `yolo_concrete4.yaml` (+ CrackSeg9k train listed twice).
- **concrete4** (from concrete3, 12 epochs, 14 Dec 13:04-16:34, SHA 6C52B938…FCA5). Test IoU (`results\compare_concrete4\`):
  CrackSeg9k 0.420 (c2 0.427), Özgenel tiles 0.760, Özgenel full 0.687, DeepCrack 0.680, SUT 0.525, DamSegment 0.493,
  MDMCS 0.802 (12 pictures), RC1841 0.603. Validation chose NO quick fix for concrete4. Much cleaner on the 6 example
  photos, but misses the very wide slab gap (photo 2). Strictly fails "no old set worse" (CrackSeg9k −0.007); user chose it.
- **CONCRETE APP (14 Dec 2026): concrete4, conf 0.05, quick fix OFF.** Backup `app\config.json.before_concrete4_2026-12-14`.
- `app\severity_recheck.py OLD NEW` (new): concrete2 → concrete4, Validation max share change 0.4 pts → rules unchanged.
- App test: see `results\app_tests\test_app_flow_final_2026-12-14.txt`. `app.py` port override env `CRACK_AI_PORT`.
- Known limitations: `RESOURCES.md` section 9, `..\README.md`. User guide: `..\USER_GUIDE.md/.docx/.pdf`.

### Cleanup 14 Dec 2026 (evening)
- Safety check via `start_app.bat` start page: both apps started (9 s / 8 s) and analysed one photo each
  (steel SCR-20261214-173919-2CA5, concrete SCR-20261214-174106-9D5E); 12/12 model fingerprints MATCH;
  STEEL_FULL / CONCRETE_FULL backup zips re-tested OK.
- `E:\STEEL_CRACK_AI` (pendrive, 8.66 GB, 64,946 files): user said YES to delete, all its backups and models were confirmed
  on D:, but Claude's Remove-Item was blocked ("protected path") → NOT deleted yet; the user deletes it by hand.
- `D:\STEEL_CRACK_AI_backup_before_restructure` (0.6 GB): KEPT (only older 13-Dec versions of files, temp files, DB snapshot).
- New `BACKUPS\DOCS_UPDATE_2026-12-14.zip` (9 files: updated PROJECT_GUIDE.md, MERGE_PLAN.md, README, RESOURCES,
  USER_GUIDE.*, both CLAUDE.md), SHA-256 6E8C39D1…AB02. Old backups unchanged.

### Cleanup 16 Dec 2026 (user's YES)
- Full list: `..\CLEANUP_LOG_2026-12-16.md` (645 items, D: free 103.8 -> 106.4 GB). All models/checkpoints, BACKUPS, raw downloads,
  app reports/DBs kept. Deleted: SOLAR `yolo11.zip` (copy of v9), second 6rainstorm zip copy, unused `yolo_solar2` + `dfs_extract\train`,
  `pvfaults_extract`, `runs\t_solar2`; CONCRETE + SOLAR `app_data\tmp` contents; 13 `__pycache__`; old `SOLAR\docs\USER_GUIDE.before_solar_*`;
  10 same-content copies in `STEEL\restored_from_backups` (originals in `STEEL\PROJECT`); 9 empty `app_run_log*.txt`.
  STEEL `app_data\tmp` NOT emptied (the user's STEEL app was running on 7860).
- New documents (top level): `USER_MANUAL.*` (full manual), `WORK_RECORD.*` (dated record; add an entry after every job),
  `USER_GUIDE.*` shortened to a 2-page quick start (old version: `SOLAR\docs\USER_GUIDE.before_manual_2026-12-16.*`).
- Rule from the user: always full `D:\MULTI_INDUSTRY_CRACK_DETECTION` paths; never change anything on E:.
