# MERGE PLAN — Steel + Concrete in D:\MULTI_INDUSTRY_CRACK_DETECTION

> **Note added 14 Dec 2026:** historical plan - the merge is DONE. Old folders named below (`E:\STEEL_CRACK_AI`,
> `D:\STEEL_CRACK_AI_models`, `D:\STEEL_CRACK_AI_data`, staging folders) are history. Current layout: `..\..\README.md`.

Written 13 Dec 2026, Phase 0 (inspection only). Nothing was installed, moved, changed or deleted.
The only thing created was a read-only copy of the zip: `D:\MULTI_INDUSTRY_staging\concrete_zip\`.
**Nothing below happens until the user types PROCEED.**

---------------------------------------------------------------------------------------------------

## 0. What was found (facts checked in Phase 0)

### 0.1 The concrete zip

- Location: `Downloads\ezyZip.zip`. It was *not* inside `E:\STEEL_CRACK_AI`.
- Size: 584 KB, 21 entries.
- Contents: `crack_inspection_pipeline.py`, 2 notebooks, `scratch_depth_test.py`, 3 `update_*depth_mm.py` scripts,
  and `web_app\` (`index.html`, `streamlit_app.py`, `server.py`, `generate_samples.py`, `knowledge_base.json`,
  4 sample `.jpg`).

### 0.2 Problems the user reported — all CONFIRMED

| # | Claim | Verified? | Evidence |
|---|---|---|---|
| 1 | Web app does not run YOLO; it "simulates" cracks from dark pixels | **YES** | `streamlit_app.py` line 90-93: `crack_mask = (lum < 75) & (abs(R-G) < 22)`. `index.html` line 898-918: same rule, **plus `Math.random()`**, so the result changes each run. `server.py` `/api/inspect` returns a fixed triage from the *file name* (`"intact"` → sound, otherwise "MODERATE"). |
| 2 | Crack depth in mm is hard-coded | **YES** | `streamlit_app.py` line 114-120 and `index.html` line 1013-1021: 1.45 mm by default, 2.85 mm if the name contains "shear", 0.65 mm if "spiderweb". `update_nb_depth_mm.py` also replaced the honest Depth-Anything code in the notebook (*"NOT physical crack penetration depth"*) with the fixed 1.45 mm. `scratch_depth_test.py` adds an invented 80 mm "recession". |
| 3 | Sample images are synthetic | **YES** | `generate_samples.py` draws random-noise "concrete" and straight dark lines with PIL `ImageDraw`. None of the 4 samples is a real photo. |
| 4 | `knowledge_base.json` = 12 short notes citing FEMA/ACI/ISO, not the real standards | **YES** | 12 entries (KB001-007, SEV001-005), 1-3 sentences each, written by the project author. The real documents are not included, and ACI/ISO standards are paid. |

**Further issues found:**

- **Fake reviewer defaults.** The Streamlit app pre-fills a reviewer named "Marcus Vance, PE, SE" with licence number "PE-94182-CIVIL". These must never be copied.
- **Random report ID.** The report ID is `np.random`, and there is no storage or history.
- **"Spalling" ticked automatically.** The "Spalling" box is ticked whenever the *sample name* contains "Bridge".

### 0.3 What was REAL in the concrete project (only in Google Colab, not in the zip)

**Dataset**

- Called **"Fresh_Concrete_Crack_Dataset"** (v2 zip).
- It is a **Roboflow export**: COCO JSON files `_annotations.coco.{train,valid,test}.json` with crack polygons.
- **Source and licence are NOT recorded** anywhere in the notebooks.

**Training (YOLO, Colab GPU)**

| Run | Start model | Settings | Saved as |
|---|---|---|---|
| `concrete_crack_seg_v1` | yolo11n-seg | 5 epochs, 640 px | — |
| `concrete_crack_seg_clean_v1` | yolo11n-seg | 30 epochs, 640, batch 8, patience 8, seed 42 | — |
| `concrete_crack_improved` | best.pt | 50 epochs, 640 | `best_improved.pt`, the one the notebook uses most |
| `concrete_fine_cracks_960` | best_improved | 30 epochs, 960, batch 4 | `best_finecracks_960.pt` |
| `concrete_cracks_1280` | best_improved | 50 epochs, 1280, batch 2 | `best_concrete_cracks_1280.pt` |

**Other parts**

- **Depth:** Depth Anything V2 (metric, VKITTI).
- **AI description:** SmolVLM via llama.cpp.
- **RAG:** all-MiniLM-L6-v2 + FAISS over the 12 notes.
- **Heatmap:** "Step 52" crack-density heatmap, a Gaussian blur of a *real* YOLO mask. This is a good idea.

**Results:** **none are recorded.** Both notebooks were saved without outputs (0 output cells), so no
mAP, IoU or F1 values exist.

### 0.4 Missing — not on C:, D: or E: (searched by name)

- Any concrete `.pt` model: `best.pt`, `best_improved.pt`, `best_finecracks_960.pt` and `best_concrete_cracks_1280.pt`
  are not present.
- The concrete dataset (`Fresh_Concrete_Crack_Dataset_v2.zip`).
- Both existed only in the user's Google Drive folder `MyDrive/CrackDetection_Backup/`.

### 0.5 Disks and GPU (13 Dec 2026)

| Item | Value |
|---|---|
| Drive C: | 22.5 GB free |
| Drive D: (internal NVMe) | **164 GB free** |
| Drive E: (USB pendrive) | 41.1 GB free |
| GPU | RTX 3050 Ti Laptop, 4 GB, driver 610.62 |

### 0.6 Steel project size (E:\STEEL_CRACK_AI)

| Part | Size |
|---|---|
| `.venv` | 4.63 GB — **not copied, rebuilt** |
| `BACKUPS` | 2.91 GB |
| `DATASET` | 0.88 GB |
| `PROJECT` (all checkpoints) | 0.16 GB |
| Code, results, docs, `rag_documents` | ~0.08 GB |
| **To copy** | **≈ 4.05 GB** |

Stays where it is on D: (paths unchanged):

- `D:\STEEL_CRACK_AI_models` — 39.3 GB (Qwen, e5, Depth Pro copy, datasets, training runs)
- `D:\STEEL_CRACK_AI_data` — 0.31 GB (reports + database)

### 0.7 Path check of the steel code

- **No paths in the code point to `E:`.** Everything is relative to the project folder, or points to `D:\STEEL_CRACK_AI_models` /
  `D:\STEEL_CRACK_AI_data`, which do not move. So the copy needs almost no code changes.
- Hard-coded port 7860: `app\config.json`, `test_app_flow.py`, `take_screenshots.py`. It stays 7860 for steel.
- The finish pop-up script is in the session scratchpad and points to `E:\...\checkpoints`. It will be re-created with the new path.

---------------------------------------------------------------------------------------------------

## a) Final folder tree

```
D:\MULTI_INDUSTRY_CRACK_DETECTION\
├── start_app.bat              one start button → opens the launcher start page
├── README.md                  how to start, choose Steel/Concrete, set up a new laptop
├── launcher\                  ONLY the small start page + its tiny server (no models, no data)
├── model_comparison\          table + side-by-side example pictures (Phase 3)
├── STEEL\                     the steel project (copy of E:\STEEL_CRACK_AI without .venv) + its own new .venv
│   ├── app\  pipeline\  PROJECT\(all checkpoints)  DATASET\  results\  rag_documents\  docs\  BACKUPS\ …
│   └── CLAUDE.md  start_app.bat  setup_new_laptop.*  requirements_app.txt
└── CONCRETE\                  the rebuilt concrete project (separate code, data, model, results, docs)
    ├── app\  pipeline\  PROJECT\checkpoints\  results\  rag_documents\  docs\  .venv\
    ├── original_zip_files\    the zip's files, READ-ONLY reference — "NOT USED: simulated / hard-coded"
    └── CLAUDE.md  start_app.bat  setup_new_laptop.*  requirements_app.txt

Kept separate (outside the main folder, as now):
D:\STEEL_CRACK_AI_models\      steel datasets, tiles, training runs (unchanged)
D:\STEEL_CRACK_AI_data\        steel reports + database (unchanged)
D:\CONCRETE_CRACK_AI_models\   NEW: concrete datasets, tiles, training runs
D:\CONCRETE_CRACK_AI_data\     NEW: concrete reports + database
```

**Large generic downloads** (Qwen3-VL-2B, e5-small-v2, `depth_pro.pt`):

- **Default:** concrete *reads* these from `D:\STEEL_CRACK_AI_models`. They are general-purpose models, not steel data, and are never written to, so no extra ~6 GB is needed.
- If you want them fully separate, say so and I will copy them (+≈6 GB, ~10 min).

## b) Copying the steel project safely (Phase 1)

| Step | What happens | Time |
|---|---|---|
| 1 | **Backup first** (see i) | 5 min |
| 2 | `robocopy E:\STEEL_CRACK_AI D:\MULTI_INDUSTRY_CRACK_DETECTION\STEEL /E /XD .venv __pycache__` — **copy, not move**. E: stays untouched and working. | 10-20 min (read speed of the USB stick) |
| 3 | Verify: every file's name and size is equal. SHA-256 of all `PROJECT\...\*.pt` (protected best/last, experiment2-6) and of all 12 BACKUPS files is equal to the originals. | 5 min |
| 4 | Build a **new `.venv`** in `STEEL\` with `setup_new_laptop.ps1` (same Python 3.14; torch from the cu132 index; `requirements_app.txt`; bitsandbytes). A copied .venv would break, so it is never copied. | 20-40 min (≈3 GB download) |
| 5 | Paths: nothing to change in the code (see 0.7). Check `app\config.json` (`data_dir` stays `D:\STEEL_CRACK_AI_data`, model experiment6, port 7860). Re-create the pop-up script with the new path. Update `CLAUDE.md` (new location). | 5 min |
| 6 | Test from the new place: YOLO on 000001 (4 cracks, as recorded); `pipeline\run_pipeline.py` on 000265; start the app; `app\test_app_flow.py` → must be **28/28**; same experiment6 scores (re-run `eval_domains.py` for experiment6 only and compare with `results\domain_comparison.md`). | 20 min |
| 7 | **Only with your permission** (after all phases): retire `E:\STEEL_CRACK_AI`. Until then both copies work, so don't use both at the same time. | — |

The new place on the internal SSD should also start faster than the pendrive (cold start was ~20 s slower from E:).

**What you do in VS Code afterwards:**

1. **File → Open Folder… → `D:\MULTI_INDUSTRY_CRACK_DETECTION`**. Or open `STEEL` / `CONCRETE` alone when working on one project.
2. Close the old `E:\STEEL_CRACK_AI` window.
3. When asked "Do you trust the authors", choose Yes.
4. Select the interpreter `STEEL\.venv\Scripts\python.exe` (Ctrl+Shift+P → "Python: Select Interpreter").

## c) What is reused from the concrete project, and what is not

**REUSED:**

- **Crack-density heatmap idea ("Step 52").** Gaussian blur of the *real* YOLO mask, shown as an extra picture. It is labelled "where predicted crack pixels are concentrated — not confidence, width, depth or severity".
- **Triage flags** (spalling, exposed / corroded reinforcement, displacement, crushing, immediate hazard).
  - They are added as **reviewer check-boxes** that the human ticks during verification.
  - They are stored as "reviewer observation", **never set automatically**, because there is no trained model for them.
  - A flag can raise the severity: for example, exposed reinforcement → at least High, marked "raised by reviewer flag".
- **The cautious wording** of the 12 notes (photo ≠ structural safety, depth limitation, human review). Kept as a small extra RAG source labelled **"project summary notes (written by the project author, not the standards)"**.
- **Layout/design ideas** from `index.html` (metrics row, triage banner), only where the steel app does not already have something equivalent.

**NOT USED, and why:**

| Item | Reason |
|---|---|
| Dark-pixel / random crack "detection" (`index.html`, `streamlit_app.py`) | Not a model; marks any dark pixel (shadows, joints, stains) and changes randomly |
| Hard-coded mm depth (1.45 / 2.85 / 0.65 mm) and the 80 mm "recession" | Invented numbers. A photo cannot measure crack depth |
| Synthetic sample images | Drawn lines on noise; not real cracks. Never used as test data or shown as examples |
| `server.py` (Flask) triage by *file name* | Not based on the picture |
| Fake reviewer "Marcus Vance, PE-94182-CIVIL" | Invented identity; our app requires the real reviewer's name |
| `knowledge_base.json` as "FEMA/ACI/ISO standards" | They are 1-3 sentence notes. The real documents are needed for citations (see g) |
| `update_*depth_mm.py`, `scratch_depth_test.py` | Only insert the hard-coded depth |
| Depth Anything V2, SmolVLM, all-MiniLM | Replaced by the already working Depth Pro / Qwen3-VL-2B / e5 + FAISS pipeline (same as steel) |

All zip files are still copied to `CONCRETE\original_zip_files\` with a `README_NOT_USED.md`. The zip itself is never deleted.

## d) Launcher and how the two apps run

1. `D:\MULTI_INDUSTRY_CRACK_DETECTION\start_app.bat` starts a tiny local start page at **http://127.0.0.1:7850**. It uses Python's standard library only, from the STEEL .venv, and opens the browser.
2. The page shows two big buttons, **Steel** and **Concrete**, with a short description and the current model and score of each.
3. Clicking a button:
   - stops the *other* app if the launcher started it;
   - starts the chosen app (`STEEL\app\app.py` on port **7860**, or `CONCRETE\app\app.py` on port **7870**), each with its own .venv;
   - waits until it answers, then redirects the browser to it.
4. **Only one app uses the GPU at a time:**
   - the launcher runs only one app at a time;
   - as a safety net, each app's worker takes a shared lock file `D:\MULTI_INDUSTRY_CRACK_DETECTION\launcher\gpu.lock` before loading any model, and waits (showing "the other app is busy") if the lock is taken. This also protects the case where someone starts an app with its own `start_app.bat`.
5. Each app keeps working on its own: `STEEL\start_app.bat` and `CONCRETE\start_app.bat`.

## e) Concrete data and model

**Option 1 — your own Colab files** (only if you still have them):

- From Google Drive `MyDrive/CrackDetection_Backup/`, download:
  - `best_improved.pt` (+ `best_concrete_cracks_1280.pt` and `best_finecracks_960.pt` if present);
  - `Fresh_Concrete_Crack_Dataset_v2.zip`.
- Put them in `D:\CONCRETE_CRACK_AI_models\from_colab\`.
- I would then:
  - re-measure them honestly on a clean Test split;
  - check duplicates;
  - **try to find the dataset's Roboflow page to learn its licence**. Without a known licence, I'd use it for study only.

**Option 2 — free public concrete segmentation data** (recommended; can be combined with Option 1):

| Dataset | Size | Licence | Masks | Pictures of |
|---|---|---|---|---|
| **Özgenel "Concrete Crack Segmentation Dataset"** (Mendeley 10.17632/jwsn7tfbrp.1) | 458 photos, 4032×3024 | CC BY 4.0 (per Dataset Ninja — confirm on the Mendeley page before download) | Pixel masks (black/white) | Real walls, columns and floors of university buildings |
| **CrackSeg9k** (Kulkarni et al. 2022, Harvard Dataverse) | 9,255 images (8,751 after a known clean-up), mostly 400×400 | Not confirmed (a Roboflow mirror says CC BY 4.0; confirm on Dataverse) | Pixel masks | Mixed: concrete walls/decks, pavement, masonry; merged from 10 public sets |
| **S2DS** (structural defects, 743 images) | 743 images | CC BY 4.0 on a Roboflow mirror (original licence to confirm) | Pixel masks, 7 classes incl. crack, **spalling, corrosion**, efflorescence | Concrete structures (bridges, buildings) |

**My proposal:**

- **Özgenel** as the core: a clear licence, and real concrete building photos at high resolution.
- **+ the concrete parts of CrackSeg9k** (walls/decks only, not roads), for variety.
- **+ S2DS**, which could later make the spalling/corrosion flags *real*: a second model, only if you want it.
- Splits by source photo. Test is never used for training or tuning.
- dHash duplicate check across all sets, so the merged sets have no copies across splits.
- Tiled at 512 like the steel data.

**Training:** the same careful method as experiment3-6:

- YOLO11s-seg, 800 px, batch 6, workers 0, AMP, AdamW.
- Two short time-tests first:
  - start from COCO `yolo11s-seg.pt`;
  - start from experiment6. It already knows "crack" and may learn faster.
- Then one full run, with the finish pop-up on.
- **If the estimate is over ~4 h, I ask first.**

## f) Fair model comparison (Phase 3)

**Candidates:**

- protected steel model (YOLO11n);
- experiment4;
- experiment6 (current steel app model);
- the new concrete model(s);
- your Colab concrete `.pt` files (if provided);
- *optionally* ONE combined steel+concrete model — only if you approve. It would take about 4-5 h, so I ask first.

**Test sets** (pixel level, same code as `pipeline\eval_domains.py`, extended):

| Material | Test set |
|---|---|
| Steel | ours 530 |
| Steel | zenodo microscope 1,865 |
| Steel | csb bridges 280 |
| Concrete | the concrete Test split |

**Method:**

- Each model predicts at its own training size.
- The confidence (0.15 / 0.25 / 0.35) is chosen **on Validation** per material, then measured **once on Test**.
- Reported per set: pixel precision, recall, IoU and F1.

**Choosing the best model:**

- **Concrete:** best Test F1 (tie → IoU) on the concrete Test set.
- **Steel:** experiment6 stays, unless a model is clearly better:
  - on "ours": IoU +0.005 **and** F1 +0.003;
  - **and** no drop on zenodo or csb.

**Output:** `D:\MULTI_INDUSTRY_CRACK_DETECTION\model_comparison\` with `comparison.md/json` and 5 side-by-side example pictures per material (original | ground truth | each model).

**You see the table and approve before any app model changes.**

## g) Concrete RAG, fact-check and severity rules

**RAG documents** (free, official where possible). Each is downloaded and checked; a document is dropped if the link fails or it is not free. The list goes in `CONCRETE\results\rag\sources.md`.

| Document | Publisher | Use |
|---|---|---|
| EM 1110-2-2002 *Evaluation and Repair of Concrete Structures* | US Army Corps of Engineers (public domain) | causes, evaluation, repair |
| *Guide to Concrete Repair* (2nd ed., 2015) | US Bureau of Reclamation (public domain) | repair methods |
| FEMA 306 *Evaluation of Earthquake Damaged Concrete and Masonry Wall Buildings* | FEMA (free, govinfo.gov — the link is already in the notebook) | damage patterns, severity |
| Bridge Inspector's Reference Manual — concrete chapters | FHWA (free) | inspection |
| Wikipedia "Concrete degradation", "Concrete cover", "Shrinkage (concrete)" | CC BY-SA | plain-language causes |
| The 12 old notes | project author | labelled **"project summary notes"**, never cited as a standard |

ACI and ISO standards are paid, so they are **not** included. They are only mentioned by name where a free document cites them.

**Same RAG engine as steel:** e5-small-v2 + FAISS, 220-word chunks with 40 overlap, a separate index in `CONCRETE\results\rag\index\`, and "causes" vs "inspection_repair" groups.

**Fact-check rules** (`CONCRETE\app\fact_rules.json`):

- Block or flag any claim of:
  - crack *depth* in mm/cm;
  - "safe" / "structurally sound" / "no risk";
  - exact width in mm without calibration;
  - a cause stated as fact.
- Causes (plastic or drying shrinkage, settlement, thermal movement, overload, reinforcement corrosion, ASR, freeze-thaw) are always shown as **"possible — needs expert confirmation"**.
- Citation numbers must exist in the retrieved hits.

**Severity rules** (`CONCRETE\app\severity_rules.json`):

- Same points system as steel: count, longest length %, max width px at 512 scale, area %, branch points (map cracking).
- **Thresholds re-calibrated on the concrete Test set.** Concrete photos have other typical widths, so the steel numbers are not copied blindly.
- The reviewer flags from c) can only *raise* the level.
- The report says "rule-based screening from the picture, not a structural assessment".

**Qwen prompt:** concrete-specific wording (wall/slab/beam/column if visible, pattern: map/diagonal/vertical/horizontal), the same cautious rules, and severity shown separately as "AI visual opinion".

## h) Time and disk space

| Step | Time | Disk on D: |
|---|---|---|
| Backup before restructure | 5-10 min | ~0.6 GB |
| Copy steel (without .venv) + verify | 20-30 min | 4.1 GB |
| New steel .venv + tests (28 checks, pipeline, eval check) | 45-70 min | 4.6 GB |
| Concrete datasets download + convert + duplicate check | 30-60 min (depends on download speed) | 3-8 GB (Özgenel ≈ 1-2 GB; CrackSeg9k ≈ 1 GB; S2DS < 1 GB) + tiles 1-2 GB |
| Concrete time-tests | 15 min | — |
| **Concrete training** (YOLO11s, 800 px, ~4-6 k tiles) | **≈ 2.5-4 h** (estimate; measured exactly by the time-test, you are asked if over 4 h) | 1 GB runs |
| Optional combined steel+concrete model | ≈ 4-5 h (ask first) | 1 GB |
| Model comparison (all candidates × 4 test sets) | 20-30 min | small |
| Concrete app (copy + concrete rules/RAG/prompt) + RAG downloads/index | 2-3 h of my work | ~0.2 GB |
| Concrete .venv | 20-40 min | 4.6 GB |
| Launcher + tests both apps + screenshots | 1-1.5 h | small |
| Docs (README, CLAUDE.md, guides md/docx/pdf both) + backup zips + SHA-256 | 1.5-2 h | ~0.2 GB |
| **Total** | **≈ 11-15 h** (about half is unattended training) | **≈ 20-26 GB** (D: has 164 GB free) |

**Keep the charger plugged in.** Training on battery was 3× slower last night; I will warn you if I see "on battery".

## i) Backup before changing anything

- `D:\STEEL_CRACK_AI_backup_before_restructure\` (new folder; nothing existing is touched) will contain:
  - all of `E:\STEEL_CRACK_AI` *except* `.venv`, `DATASET` (already in the BACKUPS zips) and `BACKUPS` (they are themselves backups and stay on E:): app, pipeline, PROJECT incl. all checkpoints, results, docs, rag_documents, configs, CLAUDE.md, scripts;
  - a full copy of `D:\STEEL_CRACK_AI_data` (reports + database, 0.31 GB);
  - `BACKUP_MANIFEST.json` with the SHA-256 of every file.
- Verified by re-hashing after the copy.
- Protected checkpoints are SHA-256 checked before, after the copy, and at the very end.
- Nothing on E:, in BACKUPS, the zip, or `D:\STEEL_CRACK_AI_models` is deleted or changed. Deleting E: happens only after everything passes **and** you say yes.

## j) Risks and limitations

- **The 3 Colab concrete models and their dataset are not here.** Without them the concrete model is new. Its scores are measured on public data, which may look different from your own concrete photos. Your own photos may need a later round, like the steel microscope case.
- **Licences:** Özgenel is CC BY 4.0 (to be confirmed on the page). CrackSeg9k and S2DS licences must be confirmed before download. Some datasets are study/research only; the README will list each licence.
- **No real crack depth:** depth stays Depth Pro = camera-to-surface distance, with the same note on both apps. The "≈ mm" size estimates stay rough (±30 %) without a scale in the photo.
- **Spalling and rebar flags** are human observations, not AI detections, unless a later S2DS model is trained and tested.
- **Two copies of the steel project** exist until you approve retiring E:. Work only in the new one after the switch.
- **Space:** each project has its own .venv (≈4.6 GB each).
- **Training on this laptop is slow** (4 GB GPU). YOLO11m does not fit, so YOLO11s is the largest usable model.
- **Rebuilding the .venv** needs internet (≈3 GB torch download).
- **`C:` has 22.5 GB free.** pip's cache goes there; I will keep ≥3 GB free (cache cleared if needed).
- **New laptop:** setup is not yet tested on another laptop (unchanged from before).

## k) Pending steel items in the new structure

- **Roboflow zips** (welding cracks, steel reuse cracks): same place as before, `D:\STEEL_CRACK_AI_models\datasets\roboflow_download\`. They are used only by `STEEL\pipeline\make_extra_datasets.py` and never mixed into concrete.
- **Grey polished cross-section microscope pictures:** `D:\STEEL_CRACK_AI_models\datasets\micro_sections\`, steel only.
- Both lead to a new steel training round later. The same "replace experiment6 only if clearly better and no drop on any steel set" rule applies.
- The model-comparison table in `D:\MULTI_INDUSTRY_CRACK_DETECTION\model_comparison\` is updated each time.

---------------------------------------------------------------------------------------------------

**Sources checked for e):**

- [Özgenel, Mendeley](https://data.mendeley.com/datasets/jwsn7tfbrp/1)
- [Özgenel, Dataset Ninja](https://datasetninja.com/concrete-crack-segmentation-dataset)
- [CrackSeg9k paper](https://arxiv.org/pdf/2208.13054)
- [CrackSeg9k clean-up note](https://arxiv.org/pdf/2410.19894)
- [S2DS on Roboflow](https://universe.roboflow.com/annotationdefects/s2ds-kd5zu)
- [DeltaSeg paper (S2DS description)](https://arxiv.org/pdf/2604.18745)

**STOP — waiting for "PROCEED".**
