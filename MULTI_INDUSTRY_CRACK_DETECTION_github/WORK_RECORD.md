# Multi-Industry Crack Detection — Work Record

**What this is:** a dated record of everything done in this project (STEEL, CONCRETE, SOLAR).
**Sources:** only `STEEL\CLAUDE.md`, `CONCRETE\CLAUDE.md`, `SOLAR\CLAUDE.md`, `RESOURCES.md`, the `results\` folders and
the logs. Nothing is invented. When a date or number was not written down, it says **"not recorded"**.
**Rule:** a new entry is added at the end of this file after every job.
**Study / research use only (non-commercial).**

Scores: STEEL and CONCRETE = pixel IoU on Test pictures never used for training (1.0 = perfect). SOLAR = box mAP50
(1.0 = perfect). Settings are always chosen on Validation pictures and measured on Test pictures.

---

## 1. Summary: models and which app uses them

| Model | Sector | Trained | Started from | Main Test score | Used by the app? Why / why not |
|---|---|---|---|---|---|
| experiment1 (protected) | Steel | before 25 Nov 2026, earlier Colab work (exact date not recorded) | YOLO11n-seg | Steelcrack IoU 0.765 | No. Read-only original, never changed |
| experiment2 | Steel | 11 Dec 2026 (40 min) | experiment1 copy | 0.769 | No: +0.003 only, below the "clearly better" rule |
| experiment3 | Steel | 12 Dec 2026 (about 2.5 h) | YOLO11s-seg (COCO) | 0.774 | No: replaced by experiment4 |
| experiment4 | Steel | 12 Dec 2026 (82 min) | experiment3 | 0.776 (weld 0.186, bridge 0.364) | No: failed on new crack types |
| experiment5 | Steel | 12–13 Dec 2026 (finished 01:35) | experiment4 | 0.758 / weld 0.779 / bridge 0.501 | No: our own Test got worse |
| experiment6 | Steel | 13 Dec 2026 (finished 06:53) | experiment5 | 0.779 / 0.776 / 0.516 | STEEL app 13–14 Dec; now the fall-back |
| **experiment7** | Steel | 13–14 Dec 2026 | experiment6 | **0.777 / 0.774 / 0.544**; CSB full photos 0.197 with quick fix | **STEEL APP** since 14 Dec 2026 (user OK; best on bridge photos, −0.002 on Steelcrack) |
| concrete1 | Concrete | 13 Dec 2026 (from ~13:20) | experiment6 copy | CrackSeg9k 0.455, Özgenel tiles 0.470 | No: replaced by concrete2 |
| concrete2 | Concrete | 13 Dec 2026 | concrete1 | CrackSeg9k 0.427, Özgenel 0.756, DeepCrack 0.474, DamSegment 0.155, RC1841 0.115 | CONCRETE app 13–14 Dec; now the fall-back |
| concrete3 | Concrete | 14 Dec 2026 08:09–11:05 | concrete2 | DeepCrack 0.670 but CrackSeg9k 0.404 | No: CrackSeg9k got worse |
| **concrete4** | Concrete | 14 Dec 2026 13:04–16:34 | concrete3 | CrackSeg9k 0.420, Özgenel 0.760, Özgenel full 0.687, DeepCrack 0.680, SUT 0.525, DamSegment 0.493, MDMCS 0.802, RC1841 0.603 | **CONCRETE APP** since 14 Dec 2026 (user OK; better everywhere except CrackSeg9k −0.007) |
| solar1 | Solar | 14 Dec 2026 18:00–18:58 | YOLO11s (COCO) | old test 0.497 (too high, see 14 Dec); clean 229: 0.497; decision set 0.313 | SOLAR app 14 Dec; now a fall-back |
| **solar2** | Solar | 14 Dec 2026 20:23–22:00 | solar1 copy | **decision set 0.528**, clean old 0.512, new sets 0.547 | **SOLAR APP** since 14 Dec 2026 (user OK; best on the decision set) |
| solar3 | Solar | 14 Dec 2026 22:02–22:48 | solar2 copy | decision set 0.512, clean old 0.491, new 0.537 | No: slightly worse than solar2 |
| experiment8 | Steel | 16 Dec 2026 19:47–22:31 | experiment7 copy | Steelcrack 0.779, weld 0.779, bridge pieces 0.494, full bridge photos 0.325 | No (not yet): Validation mean F1 0.720 vs experiment7 0.730; bridge pieces worse |
| concrete5 | Concrete | 16 Dec 22:31 – 17 Dec 00:58 | concrete4 copy | CrackSeg9k 0.413, RC1841 0.508, DeepCrack 0.692 | No: worse than concrete4 on most sets (Validation mean F1 0.682 vs 0.724) |
| solar4 | Solar | 17 Dec 2026 00:58–01:55 | solar2 copy | decision set 0.508, clean old 0.492, new 0.525 | No: worse than solar2 on every set |
---

## 2. Record by date

### Before 11 Dec 2026 (earlier project, details not recorded)
| Sector | What was done | Result / score | Files |
|---|---|---|---|
| Steel | Earlier Colab work: YOLO11n-seg trained on Steelcrack (experiment1); Qwen2.5-VL-3B prompt, RAG notes and depth method tried in a notebook | validation IoU 72.1 % (recorded) | backup zips now in `STEEL\BACKUPS\` (10 items + `depth_pro.pt`); file dates 24–25 Nov 2026 |

### 11 Dec 2026
| Sector | What was done | Result / score | Files made or changed |
|---|---|---|---|
| Steel | Restored the project on a friend's laptop (RTX 3050 Ti 4 GB, Python 3.14.3, PyTorch 2.15.0+cu132, Ultralytics 8.4.233) | dataset counts verified: 3,300 / 525 / 530 images (+ masks, edges); protected checkpoint SHA-256 MATCH | project then at `STEEL_CRACK_AI` |
| Steel | Part 1: YOLO Test evaluation of the protected model | pixel IoU 0.765, F1 0.867; mask mAP50 0.546 | `pipeline\part1_yolo_eval.py`, `results\yolo_eval\` |
| Steel | Step 0: backup inventory | no RAG/Qwen files in any zip; all .pt inside = protected | `pipeline\step0_backup_inventory.py`, `results\backup_inventory.md`, `restored_from_backups\` |
| Steel | Part 2: Depth Pro (fp16 for the 4 GB GPU) | 000001: crack 1.935 m vs ring 1.908 m, no meaningful difference | `pipeline\common.py`, `part2_depth.py`, `results\depth\` |
| Steel | Part 3: VLM Qwen3-VL-2B (4-bit) | 000001: 4 horizontal cracks, "Medium" | `pipeline\vlm_module.py`, `part3_vlm.py`, `results\vlm\` |
| Steel | Part 4: RAG (3 PDFs + FHWA repair manual + 3 notes, e5-small-v2, FAISS) | 457 passages | `pipeline\rag_module.py`, `part4_rag.py`, `results\rag\` |
| Steel | Part 5: full pipeline | 3 Test photos OK, ~260 s for 3 | `pipeline\run_pipeline.py`, `README_PIPELINE.md` |
| Steel | Part 6: final backup | 624 files, 30.5 MB | `BACKUPS\STEEL_CRACK_AI_FINAL_BACKUP_2026-12-11.zip` (SHA-256 0F5A09EB…6881) |
| Steel | Web app (Gradio): upload, review, history, dashboard, HTML/PDF report, rule-based severity, fact-check | 28 passed / 0 failed | `app\*.py`, `README_APP.md`, `start_app.bat` |
| Steel | conf / merge-gap tuning | only +0.001 IoU → kept conf 0.25 | `pipeline\improve_detection.py`, `results\model_comparison.md` |
| Steel | experiment2 fine-tune (20 epochs) | IoU 0.7652 → 0.7685 → not used | `pipeline\finetune_yolo.py` |
| Steel | App backup | 673 files, 67.1 MB | `BACKUPS\STEEL_CRACK_AI_APP_BACKUP_2026-12-11.zip` (F1346E30…F9D7) |
| Steel | Technical project guide (45 pages) | — | `STEEL\docs\PROJECT_GUIDE.md/.docx/.pdf` |
| Steel | All picture types, drag-and-drop, paste, links | 19 format cases + 13/13 browser checks OK | `app\fetch_link.py`, `analysis.py`, `config.json` |
| Steel | New design + estimated mm sizes from Depth Pro | ±30 % estimates | `app\measure.py`, `app.py`, `report.py` |

### 12 Dec 2026
| Sector | What was done | Result / score | Files made or changed |
|---|---|---|---|
| Steel | Project moved to pendrive `E:\STEEL_CRACK_AI` (C: almost full); Desktop copy then deleted | 64,918 files copied, 0 failed, checksums MATCH | — |
| Steel | experiment3 (YOLO11s-seg, 640 px, 50 epochs) | IoU 0.7737 | `pipeline\train_yolo_v3.py` |
| Steel | YOLO11m-seg tried | needs 5.4 GB GPU → not usable | — |
| Steel | Speed-up of the analysis | 93 s → 74 s per photo | `rag_module._FastE5`, `analysis.py` |
| Steel | Works on any laptop: Full / Standard / Quick modes | Quick mode 15 s per photo | `app\hardware.py`, `setup_new_laptop.bat/.ps1`, `README_NEW_LAPTOP.md` |
| Steel | experiment4 (800 px, 20 epochs) | IoU 0.7762 (0.7800 at conf 0.15) | — |
| Steel | App test | 28 passed / 0 failed | — |
| Steel | Extra datasets: BAM weld microscope (CC BY 4.0) and CSB bridges (CC BY-NC-ND 4.0) downloaded, checked (no copies of our data), converted | train 8,922 / val 964 combined | `pipeline\make_extra_datasets.py` |
| Steel | experiment5 started 21:50 | see 13 Dec | — |

### 13 Dec 2026
| Sector | What was done | Result / score | Files made or changed |
|---|---|---|---|
| Steel | experiment5 result | ours 0.758, weld 0.779, bridge 0.501 → not used (our Test worse) | `results\domain_comparison.md` |
| Steel | experiment6 (our pictures listed twice, 10 epochs; epoch 1 ran on battery, ~3 h) | 0.7793 / 0.7758 / 0.5163 → **STEEL app** (user OK) | `app\config.json` |
| All | **Restructure** to `D:\MULTI_INDUSTRY_CRACK_DETECTION` (STEEL + CONCRETE, top-level start page) | 13,855 files copied, SHA-256 OK; tests 28/0 | `launcher.py`, `start_app.bat`, `README.md`; backup `D:\STEEL_CRACK_AI_backup_before_restructure` |
| Steel | BAM raw zip deleted (user's YES); converted tiles kept | — | — |
| Concrete | CONCRETE project started (own .venv, models, app on port 7870) | — | `CONCRETE\` |
| Concrete | CrackSeg9k (concrete walls only) split by photo; 72 near-duplicates dropped | train 3,195 / val 690 / test 617 | `pipeline\make_concrete_dataset.py` |
| Concrete | concrete1 (from experiment6 copy, 40 epochs) | CrackSeg9k 0.455, Özgenel 0.470 | `results\model_comparison\` |
| Concrete | Özgenel dataset added (downloaded by the user; automatic download was blocked) → concrete2 | CrackSeg9k 0.427, Özgenel 0.756 → **CONCRETE app** | — |
| Steel + Concrete | "Quick fix" for big photos (whole photo + tiles) | used with concrete2 | `pipeline\multiscale.py`, `multiscale_eval.py` |

### 14 Dec 2026
| Sector | What was done | Result / score | Files made or changed |
|---|---|---|---|
| Steel | experiment7 (+ CSB zoomed-out pieces + mosaics) | 0.777 / 0.774 / 0.544; CSB full 0.197 with quick fix → **STEEL app** (user OK) | `app\config.json` (backup `config.json.before_quickfix_2026-12-14`) |
| Steel | Severity re-check exp6 → exp7 | max change 1.9 points → rules unchanged | `app\severity_recheck.py` |
| Concrete | DeepCrack (non-commercial research) + SUT-Crack (CC BY 4.0) added; **CRACK500 skipped** (no licence) | — | `pipeline\make_bigcrack_concrete.py` |
| Concrete | concrete3 | DeepCrack 0.670, CrackSeg9k 0.404 → not used | `results\compare_concrete3\` |
| Concrete | DamSegment, RC1841, MDMCS (CC BY 4.0) checked and filtered (RC1841: 812 without crack, 590 crops, 53 near-duplicates … dropped) | — | `pipeline\check_mendeley_concrete.py`, `make_mendeley_concrete.py` |
| Concrete | concrete4 | see section 1 → **CONCRETE app** (user OK), quick fix OFF (Validation chose it) | `app\config.json` (backup `config.json.before_concrete4_2026-12-14`) |
| Steel + Concrete | Cleanup (evening): apps checked; E: deletion blocked by the tool (user deletes by hand) | 12/12 fingerprints MATCH | `BACKUPS\STEEL_FULL_BACKUP_2026-12-14.zip` (690A3E49…9198), `CONCRETE_FULL_BACKUP_2026-12-14.zip` (C34B1DA9…123A), `DOCS_UPDATE_2026-12-14.zip` (6E8C39D1…AB02) |
| Solar | SOLAR project started (port 7880) with the user's own Roboflow dataset (CC BY 4.0) | ~30 % of valid/test were near-copies of train → re-split: 1,531 / 329 / 328 | `SOLAR\pipeline\make_solar_dataset.py` |
| Solar | Search for solar crack-mask data | nothing with masks + clear licence → no segmentation model | — |
| Solar | solar1 (YOLO11s detection, 6 classes, 80 epochs) | Test mAP50 0.497 → **SOLAR app** (conf 0.15, user accepted) | `SOLAR\app\*`, `launcher.py` (third button) |
| Solar | App test | 46 passed / 0 failed | `SOLAR\results\app_tests\test_results.md` |
| Solar | Backup | 261 files, 144.1 MB | `SOLAR_FULL_BACKUP_2026-12-14.zip` (D6F68BA8…E723) |
| Solar | Roboflow rule (user): Roboflow for SOLAR only, CC BY 4.0 / Public Domain only; 5 new sets used (see section 3) | — | `pipeline\extract_new_solar.py`, `make_solar2_dataset.py` |
| Solar | solar2 and solar3 trained and compared | see section 1 → **solar2 = SOLAR app** (conf 0.20, user OK) | `app\config.json` (backup `config.before_solar2_2026-12-14.json`), `results\compare_solar3\` |
| Solar | Severity re-check for solar2 | Val agreement 76.2 % (current rules) vs 71.2 % → rules unchanged | `app\recheck_severity_solar2.py` |
| All | Final app tests on spare ports | SOLAR 46/0, STEEL 33/0, CONCRETE 37/0; start page: all 3 apps started and analysed a photo | `results\app_tests\test_app_flow_final_2026-12-14.txt` |
| All | Documents updated: README, RESOURCES (+ future work), USER_GUIDE, PROJECT_SUMMARY (new) | — | `PROJECT_SUMMARY.md/.docx/.pdf`, `summary_images\` |
| All | Final backups | SOLAR: 447 files, 275.1 MB; docs: 11 files | `SOLAR_FULL_BACKUP_FINAL_2026-12-14.zip` (E956AFD5…92D1), `DOCS_FINAL_2026-12-14.zip` (9692DD7E…4B09) |

### 16 Dec 2026
| Sector | What was done | Result / score | Files made or changed |
|---|---|---|---|
| All | Cleanup after the user's YES (see section 5) | 645 items deleted, D: free 103.8 → 106.4 GB | `CLEANUP_LOG_2026-12-16.md` |
| All | New documents: USER_MANUAL (full manual) and this WORK_RECORD; USER_GUIDE shortened to a quick start | — | `USER_MANUAL.*`, `WORK_RECORD.*`, `USER_GUIDE.*` |

---

## 3. Datasets added or left out, and why

| Dataset | Sector | Decision | Why |
|---|---|---|---|
| Steelcrack (our DATASET) | Steel | used | original project data |
| BAM hot-cracking weld microscope | Steel | used (experiment5–7) | model failed on microscope cracks (IoU 0.111) |
| CSB Cracks in Steel Bridges | Steel | used (512 pieces, zoomed-out pieces, full photos as test) | model failed on bridge photos; checked: no copies of our data |
| Roboflow welding / steel-reuse sets | Steel | **skipped** | user's decision: no Roboflow data for steel or concrete |
| CrackSeg9k (walls only) | Concrete | used | concrete walls; roads and other materials left out |
| Özgenel | Concrete | used | concrete photos with masks, CC BY 4.0 |
| DeepCrack | Concrete | used | wide cracks; non-commercial research only (OK for this study) |
| SUT-Crack | Concrete | used (segmentation part only) | big pavement photos |
| DamSegment, RC1841, MDMCS | Concrete | used with strict filters (crack class only) | RC1841 contains copies of other sets and 227×227 crops → removed |
| **CRACK500 bundle** | Concrete | **skipped** | no licence stated |
| S2DS | Concrete | skipped | user's choice |
| User's old concrete zip | Concrete | not used | simulated detection, hard-coded depth, synthetic samples |
| User's solar dataset (6rainstorm) | Solar | used (re-split) | ~30 % of its valid/test were near-copies of train |
| Detection for defects in solar panels v10 | Solar | only 1,400 single photos used | its 12,626 train pictures are **4-tile mosaics** of zoomed crops |
| Solar Panel Fault Dataset, Solar Panel Cracks, Bird Drop Detection, Solar Panel Damage Detection v4 | Solar | used after removing copies | CC BY 4.0 |
| pv_faults_yolo | Solar | nothing used | all 1,682 pictures were copies of the user's set |
| Older versions (v7, v9, damage v3) | Solar | skipped | same pictures as the newer version |
| 254 solar1 train pictures | Solar | left out of solar2/solar3 | they were **flipped / rotated copies** of 99 test pictures |
| Electrical Damage class | Solar | mapped to Defective | only 28 boxes (< 300) |
| EL / thermal sets (ELPV, RaptorMaps, Zenodo IR …) | Solar | skipped | different camera type, class labels only, or unclear licence |
| big_crack_examples | Steel + Concrete | test only | internet photos, unknown licence |

---

## 4. Mistakes and how they were fixed

| Date | Mistake / problem | Fix |
|---|---|---|
| 11 Dec | YOLO output saved in a nested `runs\segment\runs\segment` folder | used the real path from the log |
| 11 Dec | Qwen download failed: not enough space on C: | model cache moved to D: |
| 11 Dec | "The paging file is too small" when loading Qwen | Qwen split into 8 shards of ~500 MB |
| 11 Dec | transformers tried to load kernels that need triton (not on Windows) | `USE_HUB_KERNELS=NO` |
| 11 Dec | Qwen repeated sentences | repetition penalty + duplicate-line removal |
| 11 Dec | Depth Pro did not fit the 4 GB GPU / system memory | fp16, built on the "meta" device, analysis in a separate process |
| 11 Dec | Python certificates failed for link downloads | `truststore` |
| 12 Dec | importing sentence-transformers took ~20 s | same e5 embeddings with plain transformers |
| 13 Dec | experiment6 epoch 1 ran on battery (~3 h) | charger plugged in; battery warning added to the rules |
| 13 Dec | Özgenel and later Mendeley / Roboflow automatic downloads blocked | the user downloaded in the browser; checksums compared |
| 14 Dec | A relative path changed `E:\STEEL_CRACK_AI\app\config.json` (old pendrive copy) | reverted at once; D: not touched; rule: full D: paths only |
| 14 Dec | solar1 split checked only unflipped pictures → 99 test pictures had flipped copies in train | found during solar2 work; fair "clean 229" test made; 254 pictures left out of solar2/solar3; documented |
| 14 Dec | First solar2 build used mosaic pictures | run stopped after a few minutes; rebuilt without mosaics |
| 14 Dec | USER_GUIDE backup copy made after editing | old text restored into the backup |
| 14 Dec | Final test log would overwrite an earlier log | earlier logs kept as `*_17h.txt` |
| 14 Dec | Deleting `E:\STEEL_CRACK_AI` blocked by the tool | the user deletes it by hand |
| 16 Dec | Cleanup list said 21 same-name files; the real number was 19 (9 empty logs, not 11) | told the user; only the 19 real files deleted |

---

## 5. Backups and cleanups

**Backups** (all in `D:\MULTI_INDUSTRY_CRACK_DETECTION\STEEL\BACKUPS\`, never changed after creation):

| Date | Backup | Size | SHA-256 |
|---|---|---|---|
| before 11 Dec (not recorded) | 10 original zips + `depth_pro.pt` from the earlier project | not recorded | `depth_pro.pt` 3EB35CA6…C0CE |
| 11 Dec | STEEL_CRACK_AI_FINAL_BACKUP_2026-12-11.zip | 30.5 MB, 624 files | 0F5A09EB…6881 |
| 11 Dec | STEEL_CRACK_AI_APP_BACKUP_2026-12-11.zip | 67.1 MB, 673 files | F1346E30…F9D7 |
| 13 Dec | `D:\STEEL_CRACK_AI_backup_before_restructure\` (folder, not in BACKUPS) | 0.6 GB, 2,148 files | — |
| 14 Dec | STEEL_FULL_BACKUP_2026-12-14.zip | not recorded | 690A3E49…9198 |
| 14 Dec | CONCRETE_FULL_BACKUP_2026-12-14.zip | not recorded | C34B1DA9…123A |
| 14 Dec | DOCS_UPDATE_2026-12-14.zip | 9 files | 6E8C39D1…AB02 |
| 14 Dec | SOLAR_FULL_BACKUP_2026-12-14.zip | 144.1 MB, 261 files | D6F68BA8…E723 |
| 14 Dec | SOLAR_FULL_BACKUP_FINAL_2026-12-14.zip | 275.1 MB, 447 files | E956AFD5…92D1 |
| 14 Dec | DOCS_FINAL_2026-12-14.zip | 7.2 MB, 11 files | 9692DD7E…4B09 |
| 17 Dec | DOCS_FINAL_2_2026-12-17.zip | see entry at the end | see entry at the end |

**Cleanups** (always after a list and the user's YES):

| Date | What was deleted |
|---|---|
| 11 Dec | Ultralytics sample `bus.jpg` + `yolo11n-seg.pt`, its prediction folders, 530 copied Test images (exact copies), temporary report folder |
| 12 Dec | the Desktop (C:) copy of the project, after the move to E: |
| 13 Dec | BAM raw zip (11.4 GB; converted tiles kept) |
| 14 Dec | DamSegment classification/detection zips (not needed); SOLAR `app\measure.py` + `app\depth_view.py` (unused copies). `E:\STEEL_CRACK_AI`: NOT deleted (tool blocked it) |
| 16 Dec | `yolo11.zip` (copy of v9 zip), second copy of the 6rainstorm zip, `SOLAR\models_data\yolo_solar2` + `dfs_extract\train` (unused mosaic build), `pvfaults_extract`, `runs\t_solar2`, CONCRETE and SOLAR `app_data\tmp` contents, 13 `__pycache__` folders, old `USER_GUIDE.before_solar_*` drafts, 10 same-content copies in `STEEL\restored_from_backups`, 9 empty log files. STEEL `app_data\tmp` was skipped because the user's STEEL app was running. Full list: `CLEANUP_LOG_2026-12-16.md` |

---

## 6. New entries (added after each job)

<!-- new entries go below this line, newest last -->

### 16–17 Dec 2026 — improvement round (YOLO, depth, VLM, RAG) — nothing switched yet (waiting for the user's OK)
| Sector | What was done | Result / score | Files made or changed |
|---|---|---|---|
| All | App check after the cleanup: each app started on a spare port and analysed 1 photo; 36 screenshots for the manual | STEEL 9 s / 91 s, CONCRETE 6 s / 74 s, SOLAR 7 s / 94 s — all PASS. Fingerprints 12/12 MATCH (+ solar1–3) on 17 Dec | `manual_images\`, `results\app_tests\app_check_after_cleanup_2026-12-16.txt` |
| Steel | Flips (left-right + up-down) at test time, no training; chosen on Validation | Steelcrack 0.777 → 0.784, weld 0.774 → 0.775, bridge pieces 0.544 → 0.534, full bridge photos 0.197 → 0.215. 2nd model (experiment6) did not help | `pipeline\tta_eval.py`, `results\tta\` |
| Concrete | Same flip test | Validation chose NO flips, only conf 0.10: CrackSeg9k 0.420 → 0.397 (worse), others ±0.01 | `pipeline\tta_eval.py`, `results\tta\` |
| All | Depth check: the app re-saves photos as PNG (camera EXIF lost), but in Depth Pro the focal length cancels out of the mm size (distance ∝ focal) | mm crack sizes would NOT change; only camera distance / surface step. No change made | — |
| Steel + Concrete | VLM test: Qwen3-VL 2B vs 4B (Apache-2.0, downloaded 8.3 GB, 16 shards), current vs new severity prompt; reference = rule severity from true masks; 24 Val + 24 Test pictures | Test exact agreement: STEEL 2B-current 0.29 / 2B-new 0.38 / 4B-current 0.29 / 4B-new 0.46; CONCRETE 0.29 / 0.33 / 0.38 / 0.50. No model ever answered "Low". 4B needs 3.1–3.4 GB GPU | `pipeline\vlm_eval.py`, `make_qwen4b_shards.py`, `results\vlm_eval\`, `STEEL\models\Qwen3-VL-4B-Instruct-sharded` |
| All | RAG test: 120 questions per app written by Qwen from random passages; hit = source page in top 6 | Test recall@6 current → best: STEEL 0.85 → 0.90 (hybrid + re-ranker), CONCRETE 0.83 → 0.90 (hybrid + re-ranker), SOLAR 0.85 → 0.88 (hybrid). Re-ranker (ms-marco-MiniLM-L-6-v2, Apache-2.0) adds ~1 s per question | `pipeline\rag_eval.py`, `results\rag_eval\`, `STEEL\models\reranker_ms-marco-MiniLM-L-6-v2` |
| All | 3 short trainings (each < 4 h) from copies of the app models | experiment8, concrete5, solar4: see section 1 — none better than the app models by the Validation rule | `STEEL\models_data\yolo_exp8_csb2x.yaml`, `CONCRETE\models_data\yolo_concrete5.yaml`, `SOLAR\...\data_solar4.yaml`, `results\compare_exp8\`, `compare_concrete5\`, `compare_solar4\` |
| Steel | STEEL `app_data\tmp` emptied after the app was closed (same YES) | 346 files, 423.8 MB | `CLEANUP_LOG_2026-12-16.md` |
| All | Power: 4 "power source changed" events (16 Dec 17:42, 18:11; 17 Dec 01:12:54, 01:12:58); the queue found the charger before each training | no step failed | — |
| All | USER_MANUAL (.md/.docx/.pdf, 16 pages, 12 screenshots), USER_GUIDE shortened, this WORK_RECORD, RESOURCES (4 copies) + README updated | — | `DOCS_FINAL_2_2026-12-17.zip` (SHA-256 below) |

`STEEL\BACKUPS\DOCS_FINAL_2_2026-12-17.zip`: 54 files, 22.7 MB, integrity OK, SHA-256 `BBD407438CFFAA15146AC4404B9509E82772CE9EF7700580D3966632714C4615` (README, RESOURCES, USER_GUIDE/USER_MANUAL/WORK_RECORD/PROJECT_SUMMARY ×3, cleanup log, 3 CLAUDE.md, 36 manual screenshots; made before this line was added).
