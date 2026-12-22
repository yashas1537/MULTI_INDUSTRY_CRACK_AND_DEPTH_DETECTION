# STEEL_CRACK_AI --- Chat Progress and Recovery Notes

**Last updated:** 11 December 2026\
**Purpose:** Record the work completed in this chat so the project can
be continued without repeating steps.

------------------------------------------------------------------------

## 1. Current computer and development environment

The project is being restored and tested on a friend's Windows 11 laptop
using VS Code.

  Item                   Verified details
  ---------------------- --------------------------------------------------
  Project folder         `STEEL_CRACK_AI`
  Terminal               Windows PowerShell in VS Code
  Virtual environment    `.venv` exists and is activated
  Python                 3.14.3
  PyTorch                2.15.0+cu132
  CUDA availability      `torch.cuda.is_available()` returned `True`
  GPU                    NVIDIA GeForce RTX 3050 Ti Laptop GPU
  Dedicated GPU memory   4 GB
  Ultralytics            8.4.233

The terminal prompt currently looks like:

``` powershell
(.venv) PS STEEL_CRACK_AI>
```

A YOLO sample-image smoke test had also succeeded earlier, but the
important test in this chat was performed on the restored steel-crack
dataset.

## 2. Current project folder layout

The relevant folders currently include:

``` text
STEEL_CRACK_AI/
├── .venv/
├── BACKUPS/
│   ├── STEEL_CRACK_AI_DATASET_BACKUP.zip
│   ├── STEEL_CRACK_AI_NOTEBOOK_RECOVERY.zip
│   ├── STEEL_CRACK_AI_NOTEBOOK_RECOVERY (1).zip
│   ├── STEEL_CRACK_AI_PROGRESS_BACKUP.zip
│   ├── STEEL_CRACK_AI_PROJECT_FILES_BACKUP.zip
│   ├── STEEL_CRACK_AI_RECOVERY_PACKAGE (1).zip
│   ├── STEEL_CRACK_AI_TODAY_BACKUP.zip
│   ├── STEEL_CRACK_AI_UPDATED_BACKUP.zip
│   ├── STEEL_CRACK_AI_YOLO_BACKUP.zip
│   └── depth_pro.pt
├── DATASET/
│   ├── Train/
│   │   ├── images/
│   │   ├── masks/
│   │   └── edges/
│   ├── Validation/
│   │   ├── images/
│   │   ├── masks/
│   │   └── edges/
│   └── Test/
│       ├── images/
│       ├── masks/
│       └── edges/
├── PROJECT/
│   └── STEEL_CRACK_AI/
│       ├── checkpoints/
│       ├── config/
│       ├── models/
│       ├── outputs/
│       ├── recovery_records/
│       ├── backup_manifest.json
│       ├── progress_manifest.json
│       └── README_RECOVERY.txt
└── runs/
```

The recovery package was extracted to `PROJECT\STEEL_CRACK_AI`. The
dataset backup was extracted to `DATASET`. Original backup files were
copied into `BACKUPS`; they were not moved from their original location.

## 3. Dataset restoration --- verified

The dataset folder structure was checked. All three splits contain the
expected `images`, `masks`, and `edges` folders.

The PNG file counts were checked in PowerShell:

  Split                         Images       Masks       Edges
  ------------------------ ----------- ----------- -----------
  Train                          3,300       3,300       3,300
  Validation                       525         525         525
  Test                             530         530         530
  **Total per category**     **4,355**   **4,355**   **4,355**

This accounts for 13,065 PNG files across the three categories. The
counts match the original dataset records.

## 4. Protected YOLO11 checkpoints --- verified

The following protected checkpoint files are present:

``` text
PROJECT\STEEL_CRACK_AI\checkpoints\protected_baseline\
    experiment1_best_protected.pt
    experiment1_last_protected.pt
```

Both files have a size of 6,036,900 bytes.

Their SHA-256 fingerprints were checked and match the recorded original
fingerprints:

  --------------------------------------------------------------------------------------------------------
  Checkpoint                          SHA-256
  ----------------------------------- --------------------------------------------------------------------
  `experiment1_best_protected.pt`     `D364B99E80B7EF0ADF7E0EDE3618F732EB6DC88BC0DEEE9DE63023268738E206`

  `experiment1_last_protected.pt`     `E4BA6EB683E32314BDE9F7DAC0517D6080BEB923C7D542F8F61E1D757CD2A1EA`
  --------------------------------------------------------------------------------------------------------

**Important:** Keep these protected checkpoint files unchanged. Do not
overwrite, rename, or retrain them unless the user explicitly asks.

## 5. YOLO11 model loading --- passed

The best checkpoint was loaded using Ultralytics:

``` powershell
python -c "from ultralytics import YOLO; p=r'.\PROJECT\STEEL_CRACK_AI\checkpoints\protected_baseline\experiment1_best_protected.pt'; model=YOLO(p); print('MODEL LOADED SUCCESSFULLY'); print('Task:',model.task); print('Classes:',model.names)"
```

Observed output:

``` text
MODEL LOADED SUCCESSFULLY
Task: segment
Classes: {0: 'crack'}
```

This confirms that Ultralytics can read the checkpoint and identifies it
as a segmentation model with one class, `crack`.

## 6. Steel-crack inference test --- passed

A prediction was run on the first PNG image in `DATASET\Train\images`,
which was:

``` text
DATASET\Train\images\000001.png
```

The inference script loaded the protected best checkpoint and ran
prediction at 640-pixel image size with confidence threshold 0.25.

Observed output:

``` text
Testing image: DATASET\Train\images\000001.png

image 1/1 ...\DATASET\Train\images\000001.png:
640x640 4 cracks, 9.7ms

Speed: 37.4ms preprocess, 9.7ms inference,
42.1ms postprocess per image at shape (1, 3, 640, 640)

TEST COMPLETED
Image: 000001.png
Detections: 4
```

The model detected **4 crack instances** in this image. This is an
inference smoke test, not a full accuracy evaluation. The prediction
must still be compared with the corresponding ground-truth mask.

### Output-folder path note

The Ultralytics log reported this actual save location:

``` text
STEEL_CRACK_AI\runs\segment\runs\segment\steel_crack_test
```

The nested `runs\segment\runs\segment` path occurred because the script
used `project="runs/segment"` while Ultralytics also applied its default
segmentation output directory.

The script printed a shorter output-folder message that did not reflect
the actual nested path. Use the actual path from the Ultralytics log.

## 6b. PART 1 — YOLO Test-split evaluation — COMPLETED (11 Dec 2026)

Script: `pipeline\part1_yolo_eval.py` (run with `.\.venv\Scripts\python.exe pipeline\part1_yolo_eval.py`).
Outputs: `results\yolo_eval\` (`metrics.json`, `examples\compare_*.png`, `ultralytics_val\` plots,
`yolo_format_test\` = NEW converted copy of Test split; original DATASET untouched).
Checkpoint SHA-256 re-checked before the run: unchanged.

- Masks converted to YOLO polygons: each separate white region = one crack (regions < 10 px ignored) → 1,701 cracks in 530 images.
- Must use `workers=0` in `model.val` on this laptop (otherwise RAM runs out).

| Test split (530 images) | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box  | 0.616 | 0.503 | 0.515 | 0.310 |
| Mask | 0.689 | 0.497 | 0.546 | 0.254 |
| Pixel level (conf 0.25) | 0.858 | 0.876 | IoU 0.765 | F1 0.867 |

Interpretation: pixel-level accuracy is good (better than the recorded validation IoU 72.1%).
Instance mAP is lower mainly because one crack is often split into several pieces (or merged)
differently in prediction vs. ground truth, which instance matching penalises. Example 000001
shows the model missing the wide, dark lower-right part of a crack.

## 6c. STEP 0 — Backup inventory — COMPLETED (11 Dec 2026)

Script `pipeline\step0_backup_inventory.py` → table `results\backup_inventory.md`; useful small files copied
to `restored_from_backups\<zip name>\` (zips only read, never changed).
- No RAG documents / vector indexes / Qwen files exist in any zip.
- All YOLO .pt files inside zips are identical to the protected checkpoints.
- Notebook (`PROJECT\recovery_notebook\Untitled1 (1).ipynb`) records earlier settings, reused:
  Qwen2.5-VL-3B + cautious prompt (cell 89); RAG = 3 MD notes (cell 79) + 3 free PDFs (IAEA TCS-26,
  HSE ndt2, BIS NDT brochure; cell 233), e5-small-v2 embeddings, 220-word chunks / 40 overlap;
  depth crack-vs-31px-ring median + robust z-score (cell 203).
- User later gave permission to do all remaining parts without stopping between parts.

## 6d. PART 2 — Depth Pro — COMPLETED (11 Dec 2026)

- Not pip-installed (its pyproject pins numpy<2, which would break .venv). Code is imported directly from
  `PROJECT\STEEL_CRACK_AI\models\depth\ml-depth-pro\src` via sys.path; installed only `timm`, `pillow-heif`.
- Checkpoint loaded in place from `BACKUPS\depth_pro.pt` (not copied).
- Fix for 4 GB GPU: build model on CPU, convert to fp16, then move to GPU → peak 3.69 GB, ~16 s/image.
  (Automatic CPU fp32 fallback if GPU runs out of memory.)
- Shared code: `pipeline\common.py` (YOLO, Depth Pro, crack-vs-ring depth stats, colour map).
  Script: `pipeline\part2_depth.py`. Outputs: `results\depth\000001_*` (colour map, raw .npy metres, overlay, stats JSON).
- Test 000001: 4 cracks, 2,077 px (0.79%). Crack depth median 1.935 m (min 1.797 / mean 1.923 / max 2.015);
  surrounding ring median 1.908 m; difference 27 mm, robust z = 0.31 → no meaningful difference.
  Depth map is a smooth tilt (camera at an angle); crack not visible in depth.
- LIMITATION: Depth Pro = camera-to-surface distance, NOT crack depth into steel. Absolute metres are also
  uncertain (no camera focal length known; Depth Pro guessed 1220 px).

## 6e. PART 3 — VLM (Qwen3-VL) — COMPLETED (11 Dec 2026)

- Model: `Qwen/Qwen3-VL-2B-Instruct` (smallest Qwen3-VL), 4-bit NF4 via bitsandbytes, vision encoder kept fp16.
  GPU peak 1.73 GB, load ~10 s, answer ~15 s. (Earlier Colab work used Qwen2.5-VL-3B.)
- Installed: transformers 5.27.0, accelerate 1.16.0, bitsandbytes 0.50.2.
- **Model downloads are stored on D:** `D:\STEEL_CRACK_AI_models\hf_cache` (C: had only ~6 GB free → first
  download failed "not enough space"). Set in `pipeline\common.py` (env `STEEL_CRACK_MODEL_CACHE` overrides).
- Fix: `USE_HUB_KERNELS=NO` (transformers tried to load liger kernels needing triton, not on Windows).
- Code: `pipeline\vlm_module.py` (QwenVL class + prompt), `pipeline\part3_vlm.py`.
- Input: original image + YOLO red overlay + YOLO numbers (count, area px/%, per-crack location/orientation/
  length/width). Output `results\vlm\000001_prompt.txt`, `_description.md`, `_vlm.json`, `_overlay.png`.
- Result 000001: 4 horizontal, mostly straight cracks in lower part; lengths 174/48/78/23 px; "Medium" severity
  (AI screening opinion only).

## 6f. PART 4 — RAG — COMPLETED (11 Dec 2026)

- Documents in `rag_documents\` (all free): IAEA TCS-26 NDT, HSE ndt2 best practice, BIS NDT brochure
  (same 3 PDFs as the earlier notebook, re-downloaded) + NEW FHWA-IF-13-020 "Repair and Retrofit of Fatigue
  Cracks in Steel Bridges" (for repair guidance) + 3 short ISO/ASTM summary notes re-created from notebook cell 79.
  List + URLs: `results\rag\sources.md`.
- Embeddings `intfloat/e5-small-v2` on CPU (sentence-transformers 6.3.0); FAISS 1.16.1 IndexFlatIP; 220-word
  chunks / 40 overlap, per PDF page → 457 chunks. Index: `results\rag\index\`. Answer writer: Qwen3-VL-2B 4-bit.
- Code: `pipeline\rag_module.py`, `pipeline\part4_rag.py`. Test answer: `results\rag\answer.md` / `.json`
  (inspection steps from HSE p.8/11/12, repair steps from FHWA p.45, each step cited).
- **Problem fixed — "The paging file is too small" (os error 1455):** Windows page file is only ~6.8 GB (C: almost
  full), and the single 4.3 GB Qwen weights file needs that much free commit memory at once.
  Fix: `pipeline\make_qwen_shards.py` made a one-time copy split into 8 × ~500 MB shards at
  `D:\STEEL_CRACK_AI_models\Qwen3-VL-2B-Instruct-sharded`; `vlm_module.py` uses it automatically.
  Also free the embedding model before loading Qwen. (Freeing space on C: would also help.)
- Fixed repetition in answers: repetition_penalty 1.1, no_repeat_ngram_size 12, duplicate-line removal.
  (no_repeat_ngram also blocks copying long prompt phrases → the closing disclaimer is now added by code.)

## 6g. PART 5 — Full pipeline — COMPLETED (11 Dec 2026)

- `pipeline\run_pipeline.py img1 [img2 ...]` — stages run one model at a time across all images:
  YOLO → Depth Pro (GPU, freed) → RAG search (CPU, freed) → Qwen3-VL loaded once for description + RAG answer.
- Output: `results\reports\<stem>_report.html` (self-contained, images embedded) + `_report.json`;
  intermediate files in `results\reports\work\<stem>\` (overlay.png, depth_metres.npy).
- Tested on Test 000001 (4 cracks, 0.79%), 000265 (6 cracks, 0.38%), 000397 (1 crack, 2.71%): all OK,
  ~260 s for 3 images; GPU peak 3.69 GB (Depth Pro).
- Fixes: severity parsed from the Qwen "Severity" line; RAG question contains only a short crack summary
  (passing the full description confused the 2B model); text before the "Inspection" heading is dropped.
- How to run: `README_PIPELINE.md`.
- Known weaknesses: Qwen 2B tends to say "Medium" severity for everything; its location words sometimes differ
  from YOLO's grid location; RAG answers are general guidance (FHWA manual is bridge-focused).

## 6h. PART 6 — Final backup — COMPLETED (11 Dec 2026)

- `pipeline\part6_backup.py`: re-checks SHA-256 of both protected checkpoints (both MATCH section 4), then
  creates `BACKUPS\STEEL_CRACK_AI_FINAL_BACKUP_2026-12-11.zip` (never overwrites; existing backups untouched).
- Contains: pipeline\, results\ (without the 530 copied Test images and reports\work temp files), configs,
  restored_from_backups\, rag_documents\, README_PIPELINE.md, CLAUDE.md, BACKUP_MANIFEST.json.
- Excludes: DATASET, .venv, model downloads on D:, depth_pro.pt, .pt checkpoints.
- Result: 624 files, 30.5 MB, zip integrity test OK, SHA-256
  `0F5A09EB2A233DF5D3DAA93F19734FF97B504FD31C3A58DD4A5BC3F75CD88681`. All 10 older BACKUPS items unchanged.
  (This CLAUDE.md copy is newer than the one inside the zip only by these 3 lines.)

## ALL 6 PARTS DONE. Run a new image: see README_PIPELINE.md

## 6i. WEB APP — COMPLETED (11 Dec 2026)

Start: double-click `start_app.bat` (opens http://127.0.0.1:7860). Guide: `README_APP.md`.
- Gradio 6.33.0 app in `app\` with tabs Upload & Analyse | Review & Verify | History | Dashboard | About.
  Packages added: gradio 6.33.0, gradio_client 2.7.2, imageio-ffmpeg 0.8.2, pandas 3.1.2, playwright 1.66.0
  (screenshots only, uses installed Edge), psutil.
- Files: `app.py` (UI), `worker.py` (runs ONE analysis in a separate process), `analysis.py` (YOLO → Depth Pro →
  RAG → Qwen, reuses `pipeline\`), `severity.py` + `severity_rules.json`, `fact_check.py` + `fact_rules.json`,
  `report.py` (HTML + PDF via Edge headless), `storage.py` (SQLite), `config.json`, `calibrate_severity.py`,
  `make_test_inputs.py`, `test_app_flow.py`, `take_screenshots.py`, `app_backup.py`.
- Data (reports, uploads, DB `steel_crack_app.db`): **`D:\STEEL_CRACK_AI_data\`** (set in `app\config.json`).
- Report statuses: PENDING HUMAN VERIFICATION → VERIFIED (approve) / REJECTED / NEEDS RE-INSPECTION. AI version and
  every human review are both stored. Only APPROVE makes VERIFIED (reviewer name + date shown on HTML/PDF).
- Severity = rule-based points from YOLO numbers (count, longest length % of diagonal, max width at 512-px scale,
  area %, branch points). Low ≥0, Medium ≥4, High ≥7, Critical ≥10 pts; width ≥30 px → at least High.
  Calibrated on 530 Test images: None 0.9 %, Low 48.9 %, Medium 41.3 %, High 7.9 %, Critical 0.9 %
  (`results\app\severity_calibration.md`). Qwen severity shown separately as "AI visual opinion".
- RAG: added free cause documents (FHWA NHI-16-016 fatigue/fracture, NIST Monograph 156 SCC, NASA SP-8082 SCC,
  4 Wikipedia articles) → 1,491 chunks. `rag_module.DOC_GROUPS` filters "causes" vs "inspection_repair" docs.
- **Memory fixes (important on this laptop; other programs already use ~13 GB of commit memory):**
  - Depth Pro now built on the "meta" device and weights loaded straight to GPU (`common._build_depth_pro`);
    patch encoder runs 7 tiles at a time; GPU cache emptied between stages. Same result (±3 mm), ~7 s/image.
  - On Windows every GPU allocation is also charged to system commit memory → Depth Pro still peaks ~6.8 GB
    commit in its process. So the app runs each analysis in `worker.py` (separate process); the app process
    itself never imports torch (~0.6 GB). `md_to_html` moved to `pipeline\text_utils.py` for that reason
    (`run_pipeline.py` re-exports it and still works).
  - Windows grew pagefile.sys on C: to 11.8 GB once (C: dropped to 0.2 GB free); it shrank again by itself.
- Tests: `app\test_app_flow.py` → 28 passed / 0 failed (3 Test images, no-crack crop, 18 s video, approve with
  edits, reject + re-review, needs re-inspection, history filters, PDF VERIFIED check, dashboard).
  Screenshots: `results\app_tests\screenshots\`.
- Model improvement: conf/merge-gap tuning (`pipeline\improve_detection.py`, chosen on Validation, measured on
  Test) → best conf 0.15 + 3 px gap gave only IoU +0.001 / F1 +0.0006 → **kept conf 0.25, no merge**
  (`results\model_comparison.md`). Fine-tune: see 6j.

## 6j. Fine-tune experiment2 + app backup — COMPLETED (11 Dec 2026)

- Train/Val converted to YOLO format on D: (`pipeline\make_yolo_trainset.py` → `D:\STEEL_CRACK_AI_models\yolo_trainval`).
- `pipeline\finetune_yolo.py --epochs 20`: COPY of protected best, AdamW lr0 0.0002, batch 8, workers=0,
  ~2 min/epoch, 40 min total. Logs `D:\STEEL_CRACK_AI_models\runs\experiment2`; model
  `PROJECT\STEEL_CRACK_AI\checkpoints\experiment2\experiment2_best.pt`.
- Test (conf 0.25): IoU 0.7652 → 0.7685 (+0.0033), F1 0.8670 → 0.8691 (+0.0021). Below "clearly better" rule
  (+0.005 / +0.003) → **app still uses the protected model**.
- End of session: protected SHA-256 both MATCH. Backup `BACKUPS\STEEL_CRACK_AI_APP_BACKUP_2026-12-11.zip`
  (673 files, 67.1 MB, integrity OK, SHA-256 F1346E308452EE9D733F2B3388BF766D106AD89B60B443D07BAE14D13DF4F9D7),
  made by `app\app_backup.py`. Older BACKUPS untouched. (This 6j section was written after the zip.)
- `pipeline\run_pipeline.py` re-tested after the changes (000265, 50 s): works. `results\rag\answer.md` refreshed.
- Cleanup (user asked): deleted root `bus.jpg` + `yolo11n-seg.pt` (Ultralytics smoke-test sample/generic model),
  `runs\segment\predict`, `predict-2` (bus outputs), `results\yolo_eval\yolo_format_test\images` (530 exact
  copies of DATASET\Test\images, MD5-checked; part1 re-copies them if re-run), `results\reports\work` (temp,
  re-created by run_pipeline). Kept `runs\segment\runs\segment\steel_crack_test\000001.jpg` (first test record).

## 6k. PROJECT GUIDE — COMPLETED (11 Dec 2026)

- `docs\PROJECT_GUIDE.md` (source), `docs\PROJECT_GUIDE.docx` (title page, Word TOC, tables, images) and
  `docs\PROJECT_GUIDE.pdf` (45 pages, exported by Word). Images copied/cropped into `docs\images\` (20 files;
  originals untouched). Documentation only: no code, models, settings or data were changed.
- Measurements made for the guide: app start 3.6 s (warm); report size image 3.88 MB, no-crack 1.60 MB,
  18 s video 13.02 MB; D: free 204.96 GB → ~52,000 image / ~15,500 video reports (3 GB reserve); frame check
  ~0.14 s/frame (120 s video: 16.6 s at 1 fps, 89.3 s at 5 fps); DB 0.39 MB for 14 reports.
- Rebuild the Word/PDF from the .md: Node `docx` script kept only in the session scratchpad (not in the project);
  easiest is to edit the .docx in Word and re-export the PDF.
- Note: C: dropped to ~1.7 GB free during this step (not caused by project files) — keep ≥3 GB free on C:.

## 6l. All image types + drag-and-drop from anywhere — COMPLETED (11 Dec 2026)

- `app\config.json`: many more `image_types` (webp, tif/tiff, heic/heif, avif, gif, jp2, jfif, ico, ppm, tga, psd …),
  more `video_types` (webm, m4v, wmv, flv, 3gp, mpg, ts), new `max_link_download_mb` 200.
- `analysis.py`: `media_type` also reads the file content (Pillow) → unknown/missing extension still works;
  `_load_image` = cv2 for jpg/png/bmp (unchanged), else Pillow fallback (pillow_heif, EXIF rotation, first frame,
  alpha on white, 16-bit scaled); `preview_image` makes a PNG preview for formats browsers can't show and for
  animated images (`D:\STEEL_CRACK_AI_data\tmp\preview`).
- New `app\fetch_link.py`: downloads a pasted/dropped link (or data: URL) to `D:\...\tmp\downloads`; unwraps
  Google/Bing image links; web page → its og:image; YouTube etc. → friendly message. Tries browser UA, then plain
  UA (Wikimedia gives 429 to fake browser UA). Uses `truststore` (Python's own certificates failed on this laptop).
- `app.py`: `gr.File(file_types=None, elem_id="upload_box")`, hidden `drop_in` File, link box + "Load link"
  (api `load_link`), `DROP_JS` in `head`: drop anywhere / Ctrl+V → hidden box or link box; blue drop overlay.
- Tests (test copy on port 7861 because the user's own app was running on 7860 — not stopped): 19 format
  cases OK, 13/13 browser drop/paste/link checks, full HEIC analysis OK (report SCR-20261211-180950-EF01,
  4 cracks, 77 s — a test report, left as PENDING). Protected SHA-256 both MATCH. No pipeline\ file changed.
- **The user's running app must be restarted to get these features.**

## 6m. New UI design + estimated measurements (mm) — COMPLETED (11 Dec 2026)

- New `app\measure.py` (numpy/OpenCV only): mm per px = Depth Pro distance (median in each crack's box) × 1000 ÷
  estimated focal length px → per-crack length/width/area mm (±30 % range), camera distance, view size, surface
  step (from existing crack_depth_stats). Cached as `item{k}_measure.json`; stored as `item["measure"]` by
  `analysis.py` for new reports; computed on demand for old ones. Shown in the app (📏 Measurements tab, summary
  cards, ≈ mm columns in crack table) and in report HTML/PDF (`report.py`, panel above the Depth Pro table).
- UI (`app.py`): hero banner with 4 steps, cards, big gradient Analyse button (`#go_btn`), empty-state panel,
  severity banner with plain advice, result sub-tabs (Measurements / Pictures / Crack table / Full report),
  icon tab names, `THEME` (Soft, Segoe UI, no web fonts). `analyse` api now has 11 outputs (2 appended at end;
  status message still contains the report ID for `test_app_flow.py`).
- Re-generated HTML/PDF only for the 9 PENDING reports with depth (to show measurements); VERIFIED/REJECTED/
  RE-INSPECTION reports left untouched. Test report SCR-20261211-182221-ED7E (HEIC, 73 s, measure stored).
- Example 000001: camera ≈1.92 m, 1 px ≈ 1.64 mm, longest crack ≈ 304 mm, widest ≈ 13 mm — likely overestimates
  if the real photos were close-ups; that is why ±30 % and the "rough estimate" warning are shown.
- Protected SHA-256 both MATCH. No pipeline\ file changed. User must restart the app to see the new design.

## 7. Earlier point of progress (superseded by 6b)

The user had difficulty locating or opening the prediction image. The
assistant asked them to open File Explorer and navigate to:

``` text
STEEL_CRACK_AI\runs
```

The user asked, "where should i see," and was told to look for a Windows
File Explorer window, use the yellow folder icon on the taskbar if
needed, and paste the path into the address bar.

The user has not yet confirmed that File Explorer opened or that the
prediction image is visible.

**Resume from here. Do not repeat dataset extraction, checkpoint
verification, or model loading.**

## 8. Suggested next actions

1.  Help the user open File Explorer and navigate to the actual output
    directory:

    ``` text
    STEEL_CRACK_AI\runs\segment\runs\segment\steel_crack_test
    ```

2.  Ask the user to open the generated prediction image and confirm
    whether the crack regions are visible.

3.  Locate the matching ground-truth mask for `000001.png` under:

    ``` text
    DATASET\Train\masks\000001.png
    ```

4.  Compare the prediction with the ground-truth mask. Do not claim
    model accuracy based only on the count of four detections.

5.  Continue restoring and testing the other project components:

    -   Depth Pro source and checkpoint (`BACKUPS\depth_pro.pt`)
    -   Qwen3-VL, taking the laptop's 4 GB VRAM limit into account
    -   RAG assets and retrieval pipeline
    -   End-to-end integration and final backup

## 9. Project constraints and important technical notes

-   Do not use U-Net.
-   Do not retrain the protected YOLO model unless explicitly requested.
-   Preserve original backups and protected checkpoints.
-   Prefer free, local solutions. Do not propose paid GPU rentals or HPC
    as the default.
-   Give the user one small step at a time, with exact Windows
    PowerShell commands.
-   Use simple English and wait for the user's output before proceeding.
-   The user is not comfortable with technical troubleshooting; clearly
    say where to paste commands and what they should expect to see.
-   The project aims to combine steel-crack segmentation, depth
    estimation, vision-language interpretation, and RAG-based technical
    retrieval.
-   Important depth-estimation limitation: Depth Pro estimates
    camera-to-visible-surface distance. It does not directly measure the
    physical penetration depth of a crack. Physical crack-depth
    measurement requires calibration or an appropriate additional
    sensing method.

## 10. Useful PowerShell commands

### Open the actual prediction output folder

``` powershell
explorer.exe "STEEL_CRACK_AI\runs\segment\runs\segment\steel_crack_test"
```

### List PNG images under the runs folder

``` powershell
Get-ChildItem ".\runs" -Recurse -Filter "*.png" | Select-Object FullName
```

If PowerShell appears to be waiting at a continuation prompt (`>>`),
press **Ctrl + C** once to cancel the unfinished command, then paste a
complete single-line command.

------------------------------------------------------------------------

**End of progress record.**

## 6n. PROJECT MOVED TO PENDRIVE E: — COMPLETED (12 Dec 2026)

- User asked (C: almost full): whole project moved from `STEEL_CRACK_AI`
  to **`E:\STEEL_CRACK_AI`** (E: = removable pendrive "android", exFAT, 57 GB). User accepted that the pendrive
  must be plugged in to use the app. BACKUPS moved too (user said "move all the files").
- Copied with robocopy (64,918 files, 8.58 GB, 0 failed, 30 min). Verified: every file name+size equal (only
  Python __pycache__ .pyc differ — harmless; 3 pandas-test .pyc files keep vanishing on E, irrelevant);
  SHA-256 of all 12 BACKUPS files + depth_pro.pt + all 4 checkpoints MATCH; protected best/last MATCH the record.
- Tested from E: torch 2.15 CUDA OK, YOLO 000001 → 4 cracks, `pipeline\run_pipeline.py` 000265 OK (162 s; slower
  than C because models load from the pendrive), app `check_upload` + history OK (18 reports).
- Then the Desktop (C:) copy was deleted. Models stay on `D:\STEEL_CRACK_AI_models`, app data on
  `D:\STEEL_CRACK_AI_data` (unchanged). Start the app: double-click `E:\STEEL_CRACK_AI\start_app.bat`.
  Open `E:\STEEL_CRACK_AI` as the folder in VS Code.
- Paths in code are relative to the project folder, so nothing in the code had to change.

## 6o. Experiment3 — bigger YOLO model — TRAINED + TESTED (12 Dec 2026)

- RESULT (Test, conf 0.25): IoU 0.7652 → 0.7737 (+0.0085), F1 0.8670 → 0.8724 (+0.0054), recall +1.6 pts,
  precision −0.5 pts. Passes the "clearly better" rule. Table in `results\model_comparison.md`.
  Protected SHA-256 both MATCH after training. App switch = `yolo_checkpoint` in `app\config.json`
  (asked the user before changing it).


- User asked to train a more accurate model. New script `pipeline\train_yolo_v3.py` (old scripts unchanged;
  protected checkpoints only copied/read). Logs: `D:\STEEL_CRACK_AI_models\runs\experiment3\` +
  `experiment3_log.txt`; best → `PROJECT\STEEL_CRACK_AI\checkpoints\experiment3\experiment3_best.pt`.
- Speed tests (min/epoch, calibrated): nano 640 ≈2, nano 1024 ≈12, small 640 ≈3 (real), small 1024 ≈20.
- Mask-grid ceiling on Test masks: best possible IoU 0.938 at 640, 0.973 at 1024 → model now 0.765, so the
  model's size/ability is the main limit, not mask resolution.
- Started: YOLO11s-seg (COCO pretrained) 640, batch 8, AdamW lr0 0.001, 50 epochs, patience 15, flipud 0.5,
  degrees 10, workers=0. ~2.5 h. Evaluate afterwards with `pipeline\improve_detection.py <best.pt>`.
- No external datasets were added (public crack sets are mostly concrete/roads; would need checking first).
- YOLO11m-seg tested: needs 5.4 GB GPU (> 4 GB) → ~38 min/epoch → not usable on this laptop.
- **experiment4** (started ~15:05): fine-tune of experiment3_best at imgsz 800, batch 6, lr0 0.0003, 20 epochs
  (~3.5 min/epoch). Log `D:\STEEL_CRACK_AI_models\runs\experiment4_log.txt`. `common.load_yolo` now sets
  `model.crack_imgsz` from the checkpoint's train_args, and `yolo_on_image` + `improve_detection.py` predict at that size.

## 6p. Analysis speed-up (12 Dec 2026)

- Measured 1 photo (Test 000265) in app\worker.py: 93 s = start+YOLO 4, Depth Pro 18, RAG 20, Qwen load 10,
  Qwen 3 answers 38 (≈19 tokens/s; double-quant on/off makes no difference).
- Fixes: (1) `rag_module._FastE5` = same e5 embeddings via plain transformers (max diff 1.5e-8, identical hits) —
  importing sentence_transformers took ~20 s from the pendrive (old `_embedder` kept for build_index + fallback);
  (2) RAG runs in a background thread during Depth Pro (`analysis.py`); (3) exact copy of depth_pro.pt on the SSD
  `D:\STEEL_CRACK_AI_models\depth_pro.pt` (SHA-256 3EB35CA6…C0CE = BACKUPS original), used by `common.py` if
  same size. Result: 93 s → 74 s (warm). Cold start can add ~20 s: .venv (8 GB) is read from USB pendrive E:.
- D: = partition of the internal NVMe SSD (same disk as C:); E: = USB SanDisk Ultra. Moving the project/.venv to
  D: would speed imports a lot — asked the user.
- Test reports made while timing (PENDING, can be deleted): SCR-20261212-145006-4587, -145441-C7A0, -145615-5D52.

## 6q. Works on any laptop — hardware modes (12 Dec 2026)

- User asked: "make the app work in all types of laptops" (their own laptop: 8 GB, GPU unknown).
- `app\hardware.py` (no torch; nvidia-smi + psutil): Full (NVIDIA ≥3.5 GB + RAM ≥12 GB: YOLO, Depth Pro, Qwen),
  Standard (Qwen needs ≥2.5 GB VRAM; Depth Pro off), Quick (no usable NVIDIA: YOLO + RAG + simple texts).
  `config.json`: `analysis_mode` auto|quick|full, `depth_on_cpu` (RAM ≥16 GB). Worker re-checks torch.cuda.
- `analysis.py`: `quick_description` (from YOLO numbers) + `quick_rag_text` (best sentences of RAG hits, cited [n]);
  ai_severity "Not assessed"; `rec["run_plan"]`; models dict says what was skipped. Report shows a mode note
  (non-Full); app shows the mode line under the banner + time hint.
- Test with GPU hidden (CUDA_VISIBLE_DEVICES=-1), Test 000265: Quick mode 15 s, same 6 cracks
  (report SCR-20261212-151008-1D4A, test report).
- Portability: `common._MODEL_CACHE` falls back to `<project>\models_cache\hf_cache` if D: missing/not writable;
  storage data dir falls back to `app_data` also when D: is not writable.
- New: `setup_new_laptop.bat/.ps1` (finds/installs Python 3.14 via winget, renames a foreign .venv, installs
  torch cu132→cu130→cu128→cu126 or CPU, bitsandbytes only with GPU, `requirements_app.txt` pins),
  `README_NEW_LAPTOP.md`; `start_app.bat` detects a non-working .venv. Setup run on THIS laptop: OK (no changes);
  fresh install on another laptop NOT tested yet.

## 6r. Experiment4 result + full app test (12 Dec 2026, ~16:45)

- experiment4 (experiment3 → 800 px, 20 epochs, 82 min): Test IoU 0.7762 / F1 0.8740 at conf 0.25;
  **0.7800 / 0.8764 at conf 0.15** (P 0.863, R 0.891). Best model so far. Table in `results\model_comparison.md`.
- App still uses the protected model + conf 0.25. Proposed switch: `yolo_checkpoint` → experiment4_best.pt and
  `yolo_confidence` 0.15 (asked the user). If switched, re-run `app\calibrate_severity.py` (severity % may shift).
- `app\test_app_flow.py` after all today's changes (Full mode, protected model): **28 passed / 0 failed**
  (test reports SCR-20261212-162427…-162838 added to the app DB, as in earlier test runs). Protected SHA-256 MATCH.

## 6s. More datasets (started 12 Dec 2026 ~20:15)

- User's own app uploads (small web images "OIP.webp", reports SCR-20261212-195341/-200107/-163526): forging crack +
  weld crack found OK; a 30 µm MICROSCOPE crack mostly missed + polishing scratches marked as cracks. Our DATASET =
  close-ups of painted steel structures (bridge-like) → model fails on unseen surface types.
- User chose ALL 3 extra datasets; project is **study/research only (non-commercial)** → CSB NC-ND licence OK.
  1. BAM "Semantic Segmentation for Hot Cracking", Zenodo 10.5281/zenodo.16919145, CC BY 4.0, segmented.zip 11.4 GB
     (weld surface light microscopy 50x/100x, PNG masks 255=crack; folders Wire→Magnification→train/mask).
     → `D:\STEEL_CRACK_AI_models\datasets\zenodo_hotcrack_download\` (curl, resumable `-C -`).
  2. CSB "Cracks in Steel Bridges", 4TU 10.4121/6162a9b6-2a20-4600-8207-e9dcd53a264a, CC BY-NC-ND 4.0, CSB_dataset.rar
     10.2 GB (entire images + json pixel lists; patch datasets 128…512, 512_512/{10_90…full}). May overlap with our
     DATASET — check with image hashes before use. → `...\datasets\csb_download\`. Windows tar (libarchive 3.8.9) for RAR.
  3. Roboflow "welding crack" (282 img) + "Steel Reuse cracks" (131 img), CC BY 4.0 — user downloads zips manually
     (YOLOv11/YOLOv8 format) into `...\datasets\roboflow_download\` (no API key needed).
- Plan: convert each to 512-px YOLO polygons (same `mask_to_polygons`), split new data train/val/test by source
  image, train from experiment4 on combined data, report per-dataset Test scores; switch app only if OUR Test
  does not get worse.
- User: "you can change models, but it must detect all crack types" → kept YOLO11s (bigger YOLO11m does not fit
  4 GB; any-laptop Quick mode needs a small model; data, not model, was the gap). No U-Net (project rule).
- Downloads verified (MD5 match both). CSB: no identical/near-identical pictures vs our DATASET (dHash, 400
  sample: nearest 25 bits vs 87 typical) → new data. Extracted only `patch datasets/512_512/50_50` + `70_30/*_corrected`
  to `datasets\csb_extract`. `make_extra_datasets.py csb`: 50_50 train split by source photo (855 train / 94 val
  photos) → train 2266 / val 254 / test 280 (authors' test) patches. `zenodo`: scales 0.5 + 0.2, crack tiles +
  0.5 negatives per positive → train 3356 / val 185 / test 1865 tiles (wire 3). `combine` → `D:\STEEL_CRACK_AI_models\
  yolo_combined` train 8922 / val 964 (hard links).
- **experiment5** started 21:50: from experiment4_best, imgsz 800, batch 6, lr0 0.0005, 25 epochs, data
  yolo_combined; ~10 min/epoch → ~02:00. Log `D:\STEEL_CRACK_AI_models\runs\experiment5_log.txt`; pop-up watcher on.
  Next: `pipeline\eval_domains.py` protected / experiment4 / experiment5 (sets ours, zenodo, csb).
- **experiment5 RESULT** (finished 01:35 13 Dec; val mask mAP50 0.705). `results\domain_comparison.md` (IoU, conf 0.25):
  ours 0.7652 (protected) / 0.7762 (exp4) / 0.7582 (exp5); microscope zenodo 0.111 / 0.186 / **0.779**;
  bridge csb 0.362 / 0.364 / **0.501**. exp5 = big gain on new types but ours −0.007 vs protected → not switched;
  asked the user (switch exp5 / short re-tune with ours weighted more). Protected SHA-256 MATCH.
- User chose re-tune → **experiment6**: from experiment5_best, 800 px, batch 6, lr0 0.0002, 10 epochs, data
  `D:\STEEL_CRACK_AI_models\yolo_combined_ours2x.yaml` (combined + our train images listed twice). Laptop ran on battery
  first (epoch 1 took ~3 h) — keep charger in. Finished 06:53. Test IoU at conf 0.25: ours **0.7793** (F1 0.8759),
  zenodo 0.7758, csb **0.5163** → best overall, passes "clearly better" vs protected. Proposed app switch:
  `yolo_checkpoint` → experiment6_best.pt, conf 0.25 (asked the user). Protected SHA-256 MATCH.
- **User said yes → APP NOW USES experiment6** (`app\config.json`, conf 0.25). `calibrate_severity.py` now uses the
  config model: None 1.3 % / Low 48.7 / Medium 42.8 / High 6.4 / Critical 0.8 % → rules unchanged.
  Model label in `analysis.MODELS["detection"]` + About tab now follow the config. `test_app_flow.py`: 28 passed /
  0 failed (test reports SCR-20261213-0739…-0744 added). To go back: set `yolo_checkpoint` to the protected path.
  Pending: Roboflow zips from the user → `datasets\roboflow_download` → converter + new round; move project E:→D:?

## 6t. RESTRUCTURE → D:\MULTI_INDUSTRY_CRACK_DETECTION (13 Dec 2026) — NEW HOME OF THIS PROJECT

**This project now lives in `D:\MULTI_INDUSTRY_CRACK_DETECTION\STEEL`. Paths above that say `E:\STEEL_CRACK_AI`,
`D:\STEEL_CRACK_AI_models` or `D:\STEEL_CRACK_AI_data` are history.** Sister project: `..\CONCRETE` (own CLAUDE.md).
Top level holds only `STEEL\`, `CONCRETE\`, `start_app.bat`, `launcher.py` (start page :7850, one app at a time), `README.md`.
- Backup first: `D:\STEEL_CRACK_AI_backup_before_restructure\` (2,148 files, 0 mismatches; excludes .venv/DATASET/BACKUPS).
- Copied (not moved) from E: (no .venv): 13,855 files, 0 failed, all names/sizes equal, SHA-256 OK (protected best/last
  MATCH; exp2 E873EE01…, exp3 AD20F22B…, exp4 F6807B57…, exp5 69D4C66C…, exp6 F19DAD3C34A26A0D…).
- Inside the project now (relative paths, no D:/E: paths in code):
  - `models\` = Qwen3-VL-2B sharded copy, `depth_pro.pt` (SHA 3EB35CA6…), `hf_cache\` (e5-small-v2). `common.MODELS_DIR`.
  - `models_data\` = yolo_trainval, extra_tiles, yolo_combined (hard links kept), datasets\csb_extract, roboflow_download,
    pretrained\yolo11s-seg.pt, runs\experiment3–6 + logs. `common.MODELS_DATA`. data.yaml files have NO `path:` key →
    Ultralytics uses the yaml's own folder (portable); `labels.cache` rebuilt automatically.
  - `app_data\` = reports + `steel_crack_app.db` (`config.json` `"data_dir": "app_data"`, relative). DB `reports.folder`
    is computed from `DATA/reports/<id>` (`storage.get_report/list_reports`), so moving the folder never breaks reports.
- New `.venv` built offline from a locked wheelhouse (`pip freeze` identical to the E: .venv; torch 2.15.0+cu132, CUDA OK).
- Tests from D: experiment6 `eval_domains` identical (ours IoU 0.7793 / F1 0.8759, zenodo 0.7758, csb 0.5163 at conf 0.25);
  `run_pipeline` 000265: 6 cracks, 61 s (was 162 s from the pendrive); `test_app_flow`: 28 passed / 0 failed.
  Independence test: old D: folders temporarily renamed → pipeline still worked → renamed back.
- Pending micro-section photos / Roboflow zips now go to `models_data\datasets\micro_sections` / `roboflow_download`.
- Old folders (`E:\STEEL_CRACK_AI`, `D:\STEEL_CRACK_AI_models`, `D:\STEEL_CRACK_AI_data`) NOT deleted — only after the
  user types YES on the listed table.

## 6u. experiment7 + quick fix + final round (13-14 Dec 2026)

- Old folders `D:\STEEL_CRACK_AI_models` and `D:\STEEL_CRACK_AI_data` no longer exist (checked 14 Dec 2026);
  `E:\STEEL_CRACK_AI` (pendrive) and `D:\STEEL_CRACK_AI_backup_before_restructure` still exist - delete only after YES.
- Roboflow data: NOT used (user's decision). All datasets, models, software, licences: `..\RESOURCES.md` (copy `RESOURCES.md`).
- **experiment7** (from experiment6; + CSB "entire images" zoomed-out pieces + Steelcrack 2x2/3x3 mosaics, 10 epochs).
  SHA `2ABC0B65…5121`. Test IoU: Steelcrack 0.7772, Zenodo 0.7744, CSB tiles 0.5440, CSB full photos 0.129 → 0.197 with
  the quick fix (exp6: 0.7793 / 0.7758 / 0.5163 / 0.128). Strictly failed "no set worse" (ours −0.002); user chose to switch.
- **Quick fix** = `pipeline\multiscale.py` (whole photo + overlapping tiles 0.6 × short side, 20 % overlap, only if short side
  ≥ 1000 px; tile cracks need conf ≥ extra_conf 0.4). Tested by `pipeline\multiscale_eval.py [--model] [--out]`.
  `analysis.detect_image` uses it when `config.json` `multiscale.enabled`; video frames unchanged.
- **STEEL APP (14 Dec 2026): experiment7, conf 0.25, quick fix ON.** Backup `app\config.json.before_quickfix_2026-12-14`.
- `app\severity_recheck.py OLD NEW` (Validation decides, Test measured): exp6→exp7 max change 1.9 pts → rules unchanged.
- `app.py` port override env `CRACK_AI_PORT`; `test_app_flow.py` uses it (tests run on 7865 while the user's app is on 7860).
- App tests: 33 passed / 0 failed (14 Dec 03:20) and final run 14 Dec evening (see `results\app_tests\test_app_flow_final_2026-12-14.txt`).
- Known limitations: see `..\RESOURCES.md` section 9 and `..\README.md`. User guide: `..\USER_GUIDE.md/.docx/.pdf`.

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
