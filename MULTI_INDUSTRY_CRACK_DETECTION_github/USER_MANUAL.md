# Multi-Industry Crack Detection — User Manual

**For:** everyone who installs, starts or uses the STEEL, CONCRETE or SOLAR app. Simple English, no computer skills needed.
**Version:** 16 December 2026 · STEEL app = experiment7 · CONCRETE app = concrete4 · SOLAR app = solar2.
**Short version:** `USER_GUIDE` (1–2 pages, quick start). **Project history:** `WORK_RECORD`. **Data, models, licences:** `RESOURCES.md`.

> This project is a **helper for inspection**, not a certified inspection. A qualified person must check and approve
> every report. **Study / research use only — not for commercial use.**

---

## 1. What the project does

You give an app a **photo or a short video**. The app:

1. finds the cracks (STEEL, CONCRETE) or the solar panel defects (SOLAR) with a **YOLO** model,
2. gives a **severity level** (None / Low / Medium / High / Critical) from fixed rules,
3. measures the **camera-to-surface distance** with **Depth Pro** and from it estimates sizes in millimetres,
4. writes an **explanation** with a small vision-language AI (**Qwen3-VL**),
5. finds **inspection and repair advice** in free technical documents (**RAG** = document search), always with the source,
6. checks the AI text with a **fact-check**, and
7. makes an **HTML and PDF report** that waits for a person to **approve, reject or ask for re-inspection**.

Everything runs **on this laptop**. Nothing is sent to the internet and nothing is paid for.

### 1.1 The three apps

| | **STEEL** | **CONCRETE** | **SOLAR** |
|---|---|---|---|
| Use it for | steel beams and bridges, painted steel, welds, weld micro-sections (microscope) | concrete walls, slabs, columns, dams, pavements, reinforced concrete | solar panels |
| What it finds | cracks, painted **red** (exact shape) | cracks, painted **red** (exact shape) + crack density map | 6 kinds of **boxes**: Physical Damage, Defective, Dusty, Bird Drop, Snow, Non Defective (healthy) |
| Model | experiment7 (YOLO11s segmentation) | concrete4 (YOLO11s segmentation) | solar2 (YOLO11s detection) |
| Address | http://127.0.0.1:7860 | http://127.0.0.1:7870 | http://127.0.0.1:7880 |

### 1.2 What the apps can and cannot do

| The apps CAN | The apps CANNOT |
|---|---|
| mark visible cracks / panel defects on photos and videos | measure how **deep** a crack goes into the material |
| count cracks and measure length, width and area in pixels | give exact millimetres (only rough estimates, ±30 %) |
| estimate mm sizes from the camera distance | see hidden faults (solar cell micro-cracks, hot spots need EL / thermal cameras) |
| suggest *possible* causes and inspection / repair steps with sources | decide "safe / not safe" or replace a certified inspection |
| keep every report, review and history | give an exact power loss for solar panels |

### 1.3 How well do the models work?

Scores on Test pictures that were never used for training (1.0 = perfect):

| App | Test set | Score |
|---|---|---|
| STEEL | Steelcrack painted-steel close-ups (530) | IoU 0.777 |
| STEEL | weld micro-sections (microscope) | IoU 0.774 |
| STEEL | steel-bridge pieces (CSB, 512 px) | IoU 0.544 |
| STEEL | full-size steel-bridge photos | IoU 0.197 (hard) |
| CONCRETE | CrackSeg9k walls / Özgenel / DeepCrack / SUT pavement / DamSegment / MDMCS / RC1841 | IoU 0.420 / 0.760 / 0.680 / 0.525 / 0.493 / 0.802 / 0.603 |
| SOLAR | decision set (553 pictures) | mAP50 0.528 |

IoU = how much the red area overlaps the true crack area. mAP50 = how well the boxes match the true boxes.

---

## 2. What the laptop needs

| Item | Minimum | This project's laptop |
|---|---|---|
| Windows | Windows 10 or 11 | Windows 11 Home |
| Memory (RAM) | 8 GB (Quick mode); 12 GB+ for Full mode | — |
| Graphics card | any; an **NVIDIA** card with ≥ 4 GB makes it Full mode | NVIDIA RTX 3050 Ti Laptop, 4 GB |
| Free disk space | about 15 GB per app (the `.venv` is about 4.6 GB and the models about 5.9 GB per app) + space for reports | D: |
| Free space on C: | keep **at least 3 GB** free (Windows needs it for memory) | — |
| Power | **keep the charger plugged in** (on battery the analysis can be many times slower) | — |

The app chooses a **mode** by itself when it starts:

| Laptop | Mode | What runs | Time per photo |
|---|---|---|---|
| NVIDIA ≥ 3.5 GB + RAM ≥ 12 GB | **Full** | YOLO, severity, Depth Pro (mm), Qwen texts, documents | about 1–2 minutes |
| NVIDIA 2.5–3.5 GB, or less RAM | **Standard** | everything except Depth Pro | under 1 minute |
| no NVIDIA card | **Quick** | YOLO, severity, crack table, documents, simple texts | about 15 seconds |

The mode is shown at the top of the app and in every report.

## 3. Set it up on a new laptop

1. **Copy the folder** `D:\MULTI_INDUSTRY_CRACK_DETECTION` to the new laptop's **internal disk** (a pendrive works but is slow).
   - You do **not** need the `.venv` folders (they only work on the laptop where they were made).
   - **Do copy** each app's `models` folder (Qwen, Depth Pro, e5). This saves downloading about 6 GB.
2. Connect to the **internet**.
3. In **each** app folder (`STEEL`, `CONCRETE`, `SOLAR`) double-click **`setup_new_laptop.bat`**.
   It installs Python 3.14 if missing, the right PyTorch (GPU or processor-only) and all packages.
   Wait until it says **SETUP FINISHED** (5–20 minutes each).
4. Double-click **`start_app.bat`** in the top folder.

Note: a fresh installation on another laptop has **not been tested yet** (the setup was only run on this laptop).
If the laptop has an NVIDIA card but the app says "not usable", update the NVIDIA driver and run the setup again.

## 4. Start and stop

1. Open the folder **`D:\MULTI_INDUSTRY_CRACK_DETECTION`**.
2. Double-click **`start_app.bat`**. A black window opens — **keep it open**.
3. The browser shows the **start page** at http://127.0.0.1:7850. Click **STEEL**, **CONCRETE** or **SOLAR**.
4. Wait 10–30 seconds until the app page opens.

The start page shows three big buttons: STEEL, CONCRETE and SOLAR.

- **Only one app runs at a time** (they share the 4 GB graphics card). Starting another app stops the running one.
- Each app can also be started alone with `STEEL\start_app.bat`, `CONCRETE\start_app.bat` or `SOLAR\start_app.bat`.
- **To stop:** close the browser tab and the black window(s).

---

## 5. Step by step: analyse a photo or video

### 5.1 Upload (tab "📤 Upload & Analyse")

![Empty upload page](manual_images/steel_1_upload_empty.png)

Give the app a file in one of these ways:

- **drag and drop** the file anywhere on the page (a blue frame appears),
- **click the upload box** and choose the file,
- **copy a picture** and press **Ctrl + V** on the page,
- **paste a link** to a picture or video in the link box and press **Load link**
  (YouTube, Instagram, Facebook and TikTok links do not work — save the video first).

Accepted: almost every picture type (JPG, PNG, WEBP, HEIC, TIFF, BMP, AVIF, GIF …) and videos (MP4, MOV, AVI, MKV,
WEBM …) up to **2 minutes** and **500 MB**. PDFs and drawings are refused.

A **preview** appears. For a video, choose how many frames per second to check (1 is fine; more = slower).

![Preview after choosing a photo](manual_images/steel_2_preview.png)

### 5.2 Analyse

Press the big **🔍 Analyse** button. A progress bar shows each step:
YOLO → severity → Depth Pro → document search → Qwen texts → fact-check → report.

![Analysis in progress](manual_images/steel_3_progress.png)

### 5.3 Read the results

At the top: a coloured **severity banner** with simple advice and **summary cards** (number of cracks, longest and
widest crack, AI opinion, time). Below are the result tabs.

![Result: severity banner and summary cards](manual_images/steel_4_result_top.png)

**a) YOLO result — the red marks or boxes (tab "🖼️ Pictures")**
- STEEL and CONCRETE paint cracks **red**. Check with your own eyes that every red part really is a crack.
- Often marked wrongly: plant stems, soil, slab edges, joints, scratches, stains, shadows.
- SOLAR draws **coloured boxes** with a number and a type. A box shows *where* a problem is, not its exact shape.

![Pictures tab: cracks in red, depth views, cross-section and report downloads](manual_images/steel_6_pictures.png)

**b) Depth and sizes (tab "📏 Measurements"; SOLAR: "📐 Depth & tilt")**
- The depth map shows the **distance from the camera to the surface** (colours = near / far).
- From that distance the app **estimates** crack length, width and area in mm (±30 %).
- This is **NOT the depth of the crack into the material.** For real crack depth an inspector needs a physical test
  (for example ultrasonic testing). For better mm sizes, put a **ruler or a coin** next to the crack.

![Measurements tab (estimated sizes, ±30 %)](manual_images/steel_5_measurements.png)

**c) Crack table (tab "📋 Crack table")** — every crack (or defect box) with location, direction, length, width
and area in pixels and ≈ mm.

**d) AI explanation (VLM) and documents (RAG) (tab "📄 Full report")**
- **Description** — what the AI (Qwen3-VL) sees in the photo.
- **Likely causes** — *possible* causes only; they always need an expert to confirm.
- **Inspection and repair advice** — taken from free technical documents. Every point shows its source as [number],
  and the list of sources (document and page) is at the end.
- **Fact-check** — corrects known AI mistakes (for example a crack depth claimed from a photo) and lists every correction.

![Full report tab](manual_images/steel_8_full.png)

![CONCRETE app: Pictures tab](manual_images/concrete_6_pictures.png)

**e) Severity**
- The level **None / Low / Medium / High / Critical** comes from **fixed rules** using the measurements
  (number, length, width, area and branches of cracks; for SOLAR: the defect type and how much of the picture it covers).
- The AI's own opinion is shown separately as **"AI visual opinion"**. **The reviewer decides the final severity.**

The report is saved automatically with status **PENDING HUMAN VERIFICATION**. If nothing is found, the app says so
clearly and still saves a report.

### 5.4 Human verification (tab "✅ Review & Verify")

![Review & Verify](manual_images/steel_9_review.png)

1. Choose a report (waiting reports come first).
2. Type your **Name** and **Role** (both required).
3. Rate each part: **Correct / Partly correct / Incorrect** (detection, depth, severity, description, causes, repair).
4. Change the texts if needed. **Your version is saved, and the AI's original is kept.**
5. CONCRETE and SOLAR: tick what you see on site (for example spalling, rust stains, exposed steel bars; for solar
   broken glass, burn marks, damaged cable, hot spot on a thermal camera). These can only **raise** the severity.
6. Choose the **final severity** and write comments.
7. Press **✔ APPROVE** (→ VERIFIED, your name and the date are printed on the report), **✖ REJECT**, or
   **↻ NEEDS RE-INSPECTION**. Every review is kept; rejected or re-inspection reports can be reviewed again.

### 5.5 HTML / PDF report

- After an analysis: tab **📄 Full report** → download the **HTML** or **PDF** file.
- Later: **History** → choose the report → **📄 Open** → download.
- After approval the PDF shows **VERIFIED** with the reviewer's name and date.
- Reports are stored in `STEEL\app_data\reports`, `CONCRETE\app_data\reports` and `SOLAR\app_data\reports`
  (one folder per report ID, for example `SCR-20261214-232008-7B4F` or `SOL-20261214-232453-32D4`).

### 5.6 History and Dashboard

![History](manual_images/steel_10_history.png)

- **🗂️ History:** search by report ID, file name or reviewer; filter by status, severity and dates (YYYY-MM-DD);
  **📄 Open** or **✍ Review / re-review**.
- **📊 Dashboard:** totals of inspections, cracks, photos vs videos, verified / pending / rejected and severity
  counts. Press **↻ Refresh** after new work.

![Dashboard](manual_images/steel_11_dashboard.png)

### 5.7 The SOLAR app at a glance

![SOLAR result with defect boxes](manual_images/solar_4_result_top.png)

- Box types: **Physical Damage** (broken or star-cracked glass, burn marks), **Defective** (the whole panel looks
  faulty), **Dusty**, **Bird Drop**, **Snow**; healthy panels get a thin green **Non Defective** box (not a defect).
- Severity: broken glass / damage = High (Critical if it covers a big part of the photo); faulty-looking panel =
  Medium / High; dust, bird droppings and snow = Low / Medium (usually a cleaning job).
- **Safety:** broken panels can still give an electric shock in daylight — only a qualified person should touch them.

### 5.8 Tips for good photos

| Do | Avoid |
|---|---|
| camera **straight above / in front of** the crack | steep angles |
| go **close**: the crack fills a good part of the photo | far-away photos of a whole bridge or building |
| good, even light | dark photos, flash glare, hard shadows |
| keep the camera still | blurry photos |
| a **ruler or coin** next to the crack | grass, soil, plants, edges and joints in the picture |

---

## 6. Settings (`app\config.json` in each app folder)

Change a value with Notepad, save, then **restart the app**. Make a copy of the file first.
**Do not change** `yolo_checkpoint` or `yolo_confidence` unless you know why: these were chosen on Validation pictures.

| Setting | Now | What it changes |
|---|---|---|
| `analysis_mode` | auto | `auto` = choose from the laptop; `quick` = fastest (no Depth Pro, no Qwen); `full` = try everything |
| `depth_on_cpu` | false | `true` = run Depth Pro on the processor when there is no suitable NVIDIA card (needs 16 GB RAM; 1–3 min per photo) |
| `depth_zoom_cracks_per_image` | 3 | how many of the biggest cracks get an extra zoomed depth view (about 7 s each); 0 = off (STEEL, CONCRETE) |
| `depth_zoom_cracks_per_video_frame` | 1 | the same for each chosen video frame |
| `depth_zoom_cracks_on_cpu` | 0 | the same when Depth Pro runs on the processor |
| `server_port` | 7860 / 7870 / 7880 | the app's address port |
| `open_browser` | true | open the browser automatically when the app starts |
| `data_dir` / `data_dir_fallback` | app_data | where reports and the database are kept (inside the app folder) |
| `image_types` / `video_types` | long lists | accepted file endings (other files are still accepted if they turn out to be pictures) |
| `max_upload_mb` | 500 | largest file accepted |
| `max_link_download_mb` | 200 | largest file downloaded from a pasted link |
| `max_image_side_px` | 2048 | bigger photos are shrunk to this size first |
| `max_video_seconds` | 120 | longest video accepted |
| `video_default_fps` / `video_max_fps` | 1 / 5 | frames checked per second (default and slider maximum) |
| `video_top_frames` | 3 | how many video frames with the most cracks get the full analysis |
| `video_min_gap_seconds` | 2 | minimum time between those chosen frames |
| `video_max_side_px` | 960 | video frames are shrunk to this size |
| `yolo_checkpoint` | experiment7 / concrete4 / solar2 | which model file finds the cracks / defects |
| `yolo_confidence` | 0.25 / 0.05 / 0.20 | how sure the model must be; lower = more marks (and more false marks) |
| `multiscale` (STEEL, CONCRETE) | STEEL on, CONCRETE off | "quick fix" for big photos: also checks overlapping tiles when the short side is ≥ 1000 px; `extra_conf` 0.4 = tile marks must be more certain |
| `post_processing.merge_gap_px` | 0 | joins crack pieces closer than this many pixels (0 = off) |
| `rag_hits_per_question` | 6 | how many document passages are used for each AI answer |
| `low_disk_warning_gb` | 3.0 | warn when C: or the data disk has less free space than this |

To go back to an older model, each app keeps a copy of its previous settings:
`STEEL\app\config.json.before_quickfix_2026-12-14` (experiment6), `CONCRETE\app\config.json.before_concrete4_2026-12-14`
(concrete2), `SOLAR\app\config.before_solar2_2026-12-14.json` (solar1).

---

## 7. Common problems and how to fix them

| Problem | What to do |
|---|---|
| **The page does not open** | look at the black window for a message; close all black windows and double-click `start_app.bat` again; wait 30 s |
| **"Port is busy" / address already in use** | an app is already running (maybe in another black window). Close all black windows, or open the address directly (7850, 7860, 7870, 7880). If it still says busy, restart the laptop |
| **"ran out of memory" (GPU)** | only one app at a time; close other programs and browser tabs; press Analyse again. If it keeps happening set `"analysis_mode": "quick"` |
| **No NVIDIA card / "GPU not usable"** | the app still works in Quick mode. Update the NVIDIA driver, then run `setup_new_laptop.bat` again |
| **Very slow / on battery** | plug in the **charger** (one training step took about 3 hours on battery instead of minutes); close other programs |
| **"Low disk space" warning** | keep at least **3 GB free on C:**; empty the Recycle Bin and delete your own big files; do **not** delete report folders by hand (the History would break) — ask for a checked cleanup instead |
| **A file is refused** | check it is a picture or video, a video is at most 2 minutes, a file at most 500 MB |
| **A pasted link does not work** | save the picture/video to the laptop first and drag it in |
| **"No Python environment found"** | on a new laptop first run `setup_new_laptop.bat` in each app folder |
| **Results look wrong** | take a closer, straight photo in good light; use the right app (steel / concrete / solar); correct the result in Review & Verify |

---

## 8. Known limitations

1. **Depth Pro measures the camera-to-surface distance, NOT the crack depth.** Real crack depth needs a physical test
   (for example ultrasonic testing). All millimetre sizes are rough estimates (±30 %).
2. **SOLAR mix-ups:** **broken or delaminated glass is often called "Dusty"**, and **impact holes are often called
   "Bird Drop"**. Bird Drop is found least well. "Defective" marks a whole panel without saying what is wrong.
   Boxes are not exact shapes. Hidden faults (cell micro-cracks, hot spots) need EL or thermal cameras.
   No exact power loss can be given from a photo.
3. **STEEL:** big full-size bridge photos are still hard (IoU about 0.2) — take closer photos.
4. **CONCRETE:** very wide gaps between slabs are found only partly; photos at an angle with grass, soil or slab
   edges can give false marks.
5. The AI texts (Qwen3-VL 2B) can be wrong or too general. They are **screening help only**; the small model often
   says "Medium". The rule-based severity and the human reviewer decide.
6. Small test sets give only rough scores (for example MDMCS 12 pictures, SUT-Crack 20).
7. **Study / non-commercial use only** (CSB and DeepCrack data are non-commercial; Ultralytics YOLO and PyMuPDF are AGPL-3.0).

---

## 9. Backups and how to restore them

All backups are in **`D:\MULTI_INDUSTRY_CRACK_DETECTION\STEEL\BACKUPS\`**. They are never changed or deleted.
The list with sizes and SHA-256 fingerprints is in `WORK_RECORD` (section 5) and `RESOURCES.md`.

| Backup | What is inside |
|---|---|
| `STEEL_FULL_BACKUP_2026-12-14.zip` | STEEL code, settings, results, reports, documents and all YOLO models (protected, experiment2–7). Not inside: `.venv`, the `models` folder (Qwen, Depth Pro, e5) and the big datasets |
| `CONCRETE_FULL_BACKUP_2026-12-14.zip` | the same for CONCRETE (concrete1–4) |
| `SOLAR_FULL_BACKUP_FINAL_2026-12-14.zip` | the same for SOLAR (solar1–3) |
| `depth_pro.pt` (in BACKUPS) | the original Depth Pro model file |
| `DOCS_FINAL_2026-12-14.zip`, `DOCS_FINAL_2_2026-12-16.zip` | README, RESOURCES, guides, manual, work record, notes |
| older zips and `depth_pro.pt` | the original project backups |

**To restore** (example: the SOLAR app):

1. Do **not** unzip over the working folder. Make a new empty folder, for example `D:\RESTORE_TEST`.
2. Right-click the zip → **Extract All…** → choose `D:\RESTORE_TEST`.
3. Compare and copy back only what you need (for example `SOLAR\app\config.json` or a checkpoint `.pt` file).
4. If a whole app folder was lost: copy the extracted folder to `D:\MULTI_INDUSTRY_CRACK_DETECTION\SOLAR`, copy the
   `models` folder from another app (the three `models` folders are identical) and run `setup_new_laptop.bat` to make
   a new `.venv`. The big training datasets are not in the zips; they are only needed for training, not for the apps.
5. Start the app and analyse one photo to check.

To check that a zip is not damaged, open PowerShell and type (example):
`Get-FileHash "D:\MULTI_INDUSTRY_CRACK_DETECTION\STEEL\BACKUPS\SOLAR_FULL_BACKUP_FINAL_2026-12-14.zip"` and compare the
result with the fingerprint in `WORK_RECORD`.

---

## 10. Where to find things

| File / folder | What it is |
|---|---|
| `USER_GUIDE.md` | 1–2 page quick start |
| `USER_MANUAL.md` | this manual |
| `WORK_RECORD.md` | everything done in the project, by date |
| `PROJECT_SUMMARY.md` | summary for the college report |
| `README.md` | overview and scores |
| `RESOURCES.md` | every dataset, model, software and document with licence and checksum |
| `start_app.bat`, `launcher.py` | start page |
| `STEEL\`, `CONCRETE\`, `SOLAR\` | the three apps (each with `app\`, `pipeline\`, `models\`, `results\`, `app_data\`, `CLAUDE.md`) |
| `STEEL\BACKUPS\` | all backups |
| `big_crack_examples\` | internet example photos — test only |
