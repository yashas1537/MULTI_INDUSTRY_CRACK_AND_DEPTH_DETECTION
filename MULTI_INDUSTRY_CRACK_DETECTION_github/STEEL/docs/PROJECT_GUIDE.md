# Steel Crack AI - Crack Detection, Depth Estimation, AI Explanation and Human Verification

**Project Guide** · Version 1.0 · 11 December 2026

> **Note added 14 Dec 2026:** this guide describes the project as it was on 11 Dec 2026. The project now lives in
> `D:\MULTI_INDUSTRY_CRACK_DETECTION\STEEL`. The old folders named here (`C:\Users\...\Desktop\STEEL_CRACK_AI`,
> `E:\STEEL_CRACK_AI`, `D:\STEEL_CRACK_AI_models`, `D:\STEEL_CRACK_AI_data`) are history: models are now in
> `STEEL\models`, reports and the database in `STEEL\app_data`. The steel app now uses **experiment7** (not the
> protected model). For current use read `..\..\USER_GUIDE.md`, `..\..\README.md` and `..\..\RESOURCES.md`.

This guide describes the STEEL_CRACK_AI project exactly as it exists on 11 December 2026. All numbers come from the project's result files (`results\`), the settings files (`app\config.json`, `app\severity_rules.json`), the project notes (`CLAUDE.md`) or from measurements made on this laptop while writing the guide. Anything that is an **estimate** is clearly marked as such.

**Quick links for everyday use:** Section 5 (how to start the app), Section 6 (how much the app can store), Section 7 (what videos the app can take) and Section 19 (troubleshooting).

---

## Table of contents

1. Title page
2. Table of contents
3. Introduction
4. System overview
5. How to start the app
6. Storage - how much the app can store
7. Video limits - what videos the app can take
8. Technologies and models used
9. Hardware and software setup
10. Dataset
11. Crack detection (YOLO11)
12. Depth estimation (Depth Pro)
13. Severity
14. AI information (Qwen3-VL + RAG)
15. The web application - user manual
16. Human verification and data storage
17. Testing
18. Limitations
19. Troubleshooting
20. Backups and safety
21. Future work
22. Appendix (commands, all settings, glossary)

---

## 3. Introduction

### 3.1 The problem: why steel crack inspection matters

Steel is used in bridges, buildings, cranes, pipelines, pressure vessels and machines. Over time, steel parts can crack because of repeated loading (**fatigue**), rust and chemical attack (**corrosion**), overloading, temperature changes or poor welding. A small crack can grow until the part breaks. Finding cracks early, and recording them clearly, is therefore an important part of keeping people safe.

Today most inspections start with a person looking at the surface. This is slow, depends on the inspector's experience, and the records (photos, notes) are often scattered. A computer tool that finds cracks in photos and videos, measures them and writes a clear report can help the inspector work faster and more consistently - **as long as a qualified person still checks the result**.

### 3.2 Goal of the project

The goal is a **free, local** (runs on one laptop, no cloud and no paid services) tool that:

- finds cracks in photos and short videos of steel surfaces,
- measures them in pixels and estimates a severity level,
- adds a depth map and an AI explanation with references to technical documents,
- produces a report, and
- requires a **human reviewer** to approve the report before it counts as "VERIFIED".

### 3.3 What the system does, in one paragraph

The user uploads an image or a video in a web page. A crack-detection model (**YOLO11**) colours the crack pixels and measures each crack. **Depth Pro** makes a map of the distance from the camera to the surface. A small vision-language model (**Qwen3-VL**), helped by a search through technical documents (**RAG**), describes the cracks and suggests possible causes and inspection/repair steps, each with a document and page reference. A **fact-check** corrects known wrong claims. A rule-based **severity** level is calculated from the measurements. Everything is put into an HTML and PDF **report** with the status "PENDING HUMAN VERIFICATION". A reviewer then rates each section, can edit the text, sets the final severity and approves, rejects or asks for re-inspection. All reports and reviews are stored and can be searched in a **History** page and summarised on a **Dashboard**.

---

## 4. System overview

![System flow: Upload - YOLO11 - Depth Pro - RAG + Qwen3-VL - Fact-check - Report - Human verification - Storage/History](images/flow_diagram.png)

| Block | What it does |
|---|---|
| 1. Upload | The user drops an image (.jpg, .jpeg, .png, .bmp) or a video (.mp4, .avi, .mov, .mkv) into the web page. Wrong types, files over 500 MB and videos over 120 seconds are refused with a friendly message. |
| 2. YOLO11 segmentation | The crack detector marks every crack pixel (a "mask"). From the mask the app measures the number of cracks, their location, orientation, length, width, area and the model's confidence. For a video it checks frames at a chosen rate and picks the 3 most severe frames. |
| 3. Depth Pro | Estimates the distance (in metres) from the camera to every point of the surface and compares the crack area with the surrounding surface. It does **not** measure how deep the crack goes into the steel. |
| 4. RAG + Qwen3-VL | RAG searches 14 free technical documents for relevant passages. Qwen3-VL looks at the image and the crack overlay and writes a description, possible causes and inspection/repair guidance, citing the passages. |
| 5. Fact-check | Fixed rules (in `app\fact_rules.json`) find sentences that are known to be wrong (for example "dye penetrant measures crack depth") and replace or annotate them. |
| 6. Report | An HTML report and a PDF with all images, tables, AI text, sources and limitations. Status: PENDING HUMAN VERIFICATION. |
| 7. Human verification | A reviewer (name and role required) rates each section, edits the text, sets the FINAL severity and presses APPROVE, REJECT or NEEDS RE-INSPECTION. |
| 8. Storage & History | Every report, the AI's original text and every human review are kept in a SQLite database and in one folder per report on drive D:. |

The models are loaded **one after another**, never together, so the whole chain fits on the laptop's 4 GB graphics card. Each analysis runs in its own short-lived worker program (`app\worker.py`); when it finishes, Windows gets all of its memory back.

---

## 5. How to start the app

### 5.1 First time on this laptop - what must already be ready

On this laptop everything is already installed. On any computer, these things must exist before the app can start:

| Item | Where | How to check |
|---|---|---|
| Python environment `.venv` | `STEEL_CRACK_AI\.venv` | The file `.venv\Scripts\python.exe` exists |
| Qwen3-VL model (split copy) | `D:\STEEL_CRACK_AI_models\Qwen3-VL-2B-Instruct-sharded` (3.97 GB) | The folder exists |
| Model download cache (embedding model, Qwen original) | `D:\STEEL_CRACK_AI_models\hf_cache` (4.10 GB) | The folder exists |
| Depth Pro weights | `BACKUPS\depth_pro.pt` (read in place, never copied) | The file exists (1.9 GB) |
| YOLO crack model | `PROJECT\STEEL_CRACK_AI\checkpoints\protected_baseline\experiment1_best_protected.pt` | The file exists |
| RAG index | `results\rag\index\` | The folder exists |
| Microsoft Edge | Already part of Windows 11 | Used only to make the PDF reports |
| Free disk space | At least 3 GB free on C: (see Section 19) | The app shows a warning if less |

### 5.2 Every time - start the app

1. Open the project folder `STEEL_CRACK_AI` in File Explorer.
2. **Double-click start_app.bat.**
3. A **black window** opens. It shows:

```text
============================================================
  STEEL CRACK AI - starting the web app ...
  Your browser will open at http://127.0.0.1:7860
  Keep THIS window open while you use the app.
  To stop the app: close this window (or press Ctrl+C).
============================================================
Data folder: D:\STEEL_CRACK_AI_data
* Running on local URL:  http://127.0.0.1:7860
```

4. After a few seconds your web browser opens the app at **http://127.0.0.1:7860** (this address only works on this laptop; nothing is sent to the internet).
5. Keep the black window open while you work.

![The app right after starting (Upload & Analyse tab)](images/app_1_upload_empty.png)

### 5.3 If the browser does not open

Open any web browser (Edge or Chrome) yourself and type this address into the address bar, then press Enter:

```text
http://127.0.0.1:7860
```

If the page says it cannot be reached, look at the black window: if it shows an error or has closed, see Section 5.7.

### 5.4 How to stop the app safely

- Close the black window (click the X in its top-right corner), **or**
- click inside the black window and press **Ctrl + C**. The window then says "The app has stopped." - press any key to close it.

Wait until a running analysis has finished before stopping; an analysis that is stopped half-way is not saved.

### 5.5 Alternative: start from VS Code or PowerShell

Open a PowerShell terminal in the project folder (in VS Code: Terminal > New Terminal) and paste:

```powershell
.\.venv\Scripts\python.exe app\app.py
```

Stop it with **Ctrl + C** in the same terminal.

### 5.6 How long things take (real measurements on this laptop)

| What | Measured time | Notes |
|---|---|---|
| App start (until the page answers) | **3.6 s** | Measured on 11 Dec 2026 with the laptop already "warm". The first start after switching the laptop on can be slower (not measured). |
| One image with cracks | **58 s, 69 s and 79 s** | Three test images in the end-to-end test (000397.png, test_000265.jpg, 000001.png) |
| One image without cracks | **7 s** | no_crack_crop.png (the AI steps are skipped) |
| One video (18 s long, 640 x 480, 1 frame per second) | **104 s** | test_video_18s.mp4: 18 frames checked, 3 frames sent to Depth Pro and Qwen |

The note under the Analyse button says "about 1-2 minutes for an image and 3-6 minutes for a video"; this is a deliberately cautious figure. See Section 7.5 for longer videos.

### 5.7 Common start problems and fixes

| Problem | What you see | Fix |
|---|---|---|
| `.venv` missing | Black window: "ERROR: the Python environment .venv was not found in ..." | The project was moved or `.venv` was deleted. Re-create it (Section 9.5). |
| Port 7860 already in use | Black window shows an error about port 7860 and closes, or the old app is still open | The app is probably already running in another black window - use that one, or close it and start again. To use another port, change `server_port` in `app\config.json` (for example 7861) and use that number in the address. |
| Low disk space on C: | A yellow warning at the top of the app: "Drive C: has only ... GB free." | Free space on C: (empty the Recycle Bin, delete large downloads). Windows needs free space on C: for memory. See Section 19. |
| Out of memory | "The computer ran out of memory (RAM). Close other programs ..." or "The analysis stopped unexpectedly ..." | Close web-browser tabs and other programs, then press Analyse again. Restarting the laptop also helps. |
| Browser does not open | Nothing happens after the black window shows "Running on local URL" | Type http://127.0.0.1:7860 manually (Section 5.3). |

---

## 6. Storage - how much the app can store

### 6.1 Where everything is saved

All app data is stored in **D:\STEEL_CRACK_AI_data**:

| Item | What it is | Size on 11 Dec 2026 |
|---|---|---|
| `steel_crack_app.db` | SQLite database: one row per report and one row per review | 0.39 MB |
| `reports\<report ID>\` | One folder per report: uploaded file, images, depth maps, overlay video, `ai_record.json`, `human_record.json`, `report.html`, `report.pdf` | 72.5 MB for 18 folders |
| `tmp\` | Temporary copies of uploaded files made by the web page | 49.7 MB |
| `edge_profile\`, `edge_profile_shots\` | Private settings folders used by Microsoft Edge when it makes PDFs and screenshots | 7.6 MB and 13.3 MB |
| **Total** | | **143.4 MB** |

Report IDs look like `SCR-20261211-162349-ED0C` (date, time and a random code).

**To change the location**, open `app\config.json` in Notepad and change the line

```text
"data_dir": "D:\\STEEL_CRACK_AI_data",
```

(write each backslash twice), save, and restart the app. If drive D: does not exist (for example on another computer), the app automatically uses the folder `app_data` inside the project (`data_dir_fallback`).

### 6.2 Measured size of one report

Measured on 11 December 2026 from the reports in `D:\STEEL_CRACK_AI_data\reports` (1 MB = 1,000,000 bytes):

| Report type | Reports measured | Size of one report | Largest parts |
|---|---|---|---|
| Image with cracks (512 x 512 test images) | 9 | **3.88 MB** on average (max 4.09 MB) | report.pdf 1.07 MB, report.html 1.05 MB, depth.npy 0.50 MB, overlay and original images 0.32 MB each, upload 0.26 MB |
| Image without cracks | 3 | **1.60 MB** | report.html 0.56 MB, report.pdf 0.34 MB, upload 0.21 MB |
| Video, 18 s, 640 x 480 | 2 | **13.02 MB** | report.html 3.39 MB, report.pdf 2.59 MB, upload.mp4 1.38 MB, overlay_video.mp4 1.23 MB, 3 depth files 0.61 MB each |

The HTML report is self-contained (all images are inside the file), which is why it is about as large as the PDF.

### 6.3 How many more reports fit on drive D:

Free space on D: measured on 11 December 2026: **204.96 GB** (of 313.5 GB). We keep **3 GB** free as a safety reserve (the app's low-disk warning level), which leaves **201.96 GB** for new reports. These numbers are **estimates**: they assume all reports are like the measured ones, and drive D: is also used by other files.

| Report type | Size per report | Calculation | Approximate number that fit |
|---|---|---|---|
| Image with cracks (like the test images) | 3.88 MB | 201,960 MB ÷ 3.88 MB | **about 52,000** |
| Image without cracks | 1.60 MB | 201,960 MB ÷ 1.60 MB | about 126,000 |
| Video like the 18 s test video | 13.02 MB | 201,960 MB ÷ 13.02 MB | **about 15,500** |
| 120 s video at 640 x 480 (**estimate**, see note) | about 21.7 MB | 201,960 MB ÷ 21.7 MB | about 9,300 |
| 120 s phone video in Full HD (**rough estimate**, see note) | about 225 MB | 201,960 MB ÷ 225 MB | about 900 |

Notes on the estimates:

- **120 s video at 640 x 480:** built from measured parts. The fixed part of a video report (HTML, PDF, 3 frames, 3 depth maps) is 13.02 - 1.38 - 1.23 = 10.41 MB. For a 120 s test video made in the same way, the upload was 4.65 MB and the overlay video 6.63 MB (both measured). 10.41 + 4.65 + 6.63 ≈ 21.7 MB.
- **Phone video:** a phone records roughly 100 MB per minute in Full HD (typical value, not measured here), so a 2-minute video is about 200 MB. The uploaded file is stored in the report folder, so the upload size dominates. Real photos from a phone camera (larger than the 512 x 512 test images) will also give larger image reports than 3.88 MB.

**In short:** drive D: has room for tens of thousands of image reports and thousands of video reports. Disk space will not be a problem for a long time, except for very large phone videos.

### 6.4 Maximum upload file size

`max_upload_mb` = **500 MB** per file (images and videos). Larger files are refused with: "The file is larger than 500 MB. Please upload a smaller file."

### 6.5 The SQLite database and its limits

SQLite is a small database stored in a single file. The database only holds text (IDs, numbers, AI text, reviews); all images and videos are in the report folders. Today it is **0.39 MB for 14 reports** (about 28 KB per report including its reviews). SQLite itself can handle files of many terabytes, so the database is **not** the limit: **free disk space on D: is the real limit**.

### 6.6 How to free space safely

1. **Close the app first.**
2. The `tmp` folder (`D:\STEEL_CRACK_AI_data\tmp`) only holds temporary copies of uploads. It is safe to delete its contents while the app is closed.
3. **Before removing old reports, make a backup** (step 4). Do not delete report folders that are still listed in the database, otherwise History will show reports whose files are missing. A few report folders (4 folders, 6.7 MB on 11 Dec 2026) belong to analyses that failed during development and are not in the database; they are harmless.
4. **To back up all app data:** close the app, then copy the whole folder `D:\STEEL_CRACK_AI_data` to another drive or USB disk (for example with File Explorer: right-click > Copy, then Paste on the other drive). Or in PowerShell:

```powershell
Compress-Archive -Path "D:\STEEL_CRACK_AI_data" -DestinationPath "E:\STEEL_CRACK_AI_data_backup.zip"
```

(Replace `E:` with your backup drive.)

### 6.7 Low-disk warning

`low_disk_warning_gb` = **3.0 GB**. When the app starts, it checks drive C: and the data drive. If either has less than 3 GB free, a yellow warning appears at the top of the page:

- "Drive C: has only X GB free. Windows needs free space on C: for memory. Please delete or move some files from C: - otherwise the AI steps may fail."
- "The data drive has only X GB free. New reports may not be saved."

The app still works, but analyses may fail. If the disk becomes completely full during an analysis, the app shows: "The disk is full. Free some space (on D: for app data, on C: for Windows) and try again." The Dashboard always shows the current free space on C: and on the data drive.

![Low-disk warning shown at the top of the app (here C: had 1.7 GB free)](images/app_history_open_lowdisk.png)

---

## 7. Video limits - what videos the app can take

### 7.1 Supported formats

**.mp4, .avi, .mov, .mkv** (`video_types`). The preview in the web page plays reliably only for .mp4; the other formats are still analysed normally. Any other file type is refused.

### 7.2 Maximum length

`max_video_seconds` = **120 seconds (2 minutes)**. A longer video is refused before any work starts, with this message (real example from the test with a 130-second video):

```text
❌ This video is 130 seconds long. The limit is 120 seconds (2 minutes). Please cut it shorter and try again.
```

### 7.3 Maximum file size

`max_upload_mb` = **500 MB** (same as for images).

### 7.4 Frames checked per second

The app does not check every frame. It takes frames at a fixed rate:

| Setting | Value | Meaning |
|---|---|---|
| `video_default_fps` | **1.0** | By default 1 frame per second is checked (an 18 s video gives 18 frames). |
| Slider in the app | **0.5 to 5.0**, steps of 0.5 | The user can choose before pressing Analyse. |
| `video_max_fps` | **5.0** | The highest rate allowed. |
| `video_max_side_px` | 960 | Frames are shrunk so that their longest side is at most 960 pixels. |

Checking a frame takes about **0.14 seconds** (measured: 120 frames in 16.6 s). More frames per second means proportionally more time for this step: a 120-second video took **16.6 s at 1 fps** but **89.3 s at 5 fps** (600 frames). It also makes the overlay video bigger (6.6 MB vs 12.3 MB).

### 7.5 Top frames for Depth Pro and the AI

`video_top_frames` = **3**, at least `video_min_gap_seconds` = **2 s** apart. Only the 3 most severe frames (ranked by severity level, score and crack area) go to Depth Pro and Qwen3-VL. The reason is the 4 GB graphics card: each Depth Pro run and each Qwen answer takes several seconds and most of the graphics memory, so sending every frame would make a video analysis take many minutes. All checked frames still appear in the timeline chart and the frame table.

![Timeline of the 18-second test video: crack area per checked frame, coloured by rule-based severity](images/video_timeline.png)

### 7.6 Approximate processing time for different video lengths (estimate)

**These are estimates**, built from two measurements: the full 18-second test video took **104 s** in the app, and the frame-checking step was timed separately for 10, 30, 60 and 120-second videos (640 x 480, 1 frame per second). The fixed part (starting the worker, Depth Pro on 3 frames, Qwen description of 3 frames, causes, repair guidance, report) is about **101 s**; only the frame-checking part grows with the video length.

| Video length | Frames checked (1 fps) | Frame-check time (measured) | Estimated total time |
|---|---|---|---|
| 10 s | 10 | 1.5 s | about 1 min 45 s |
| 30 s | 30 | 3.6 s | about 1 min 45 s |
| 60 s | 60 | 8.2 s | about 1 min 50 s |
| 120 s | 120 | 16.6 s | about 2 min |
| 120 s at 5 fps | 600 | 89.3 s | about 3 min 10 s |

Real videos with a higher resolution need more time to read, and a video in which fewer than 3 frames contain cracks finishes sooner.

### 7.7 Recording tips

- Hold the camera **steady** (or use a tripod) and move slowly.
- Use **good, even lighting**; avoid strong shadows and reflections.
- Film **close to the surface** so the crack fills a good part of the picture.
- Make sure the **crack is in focus**.
- Keep videos short: record only the area of interest (well under 2 minutes).

### 7.8 How to change the video limits

Open `app\config.json` in Notepad, change the numbers, save and restart the app:

```text
"max_video_seconds": 120,
"video_default_fps": 1.0,
"video_max_fps": 5.0,
"video_top_frames": 3,
"max_upload_mb": 500,
```

**Warning:** longer videos and more frames per second take longer to process and use more disk space (the uploaded video and the overlay video are both stored with the report). More top frames means more Depth Pro and Qwen runs (each several seconds) on the 4 GB graphics card.

---

## 8. Technologies and models used

| Part | Technology (version) | Why it was chosen |
|---|---|---|
| Crack detection | **YOLO11n-seg** (Ultralytics 8.4.233), protected checkpoint `experiment1_best_protected.pt` (6.0 MB) | Small and fast ("n" = nano), finds the exact crack pixels (segmentation), trained on this project's dataset, fits easily in 4 GB. |
| Depth | **Apple Depth Pro** (source code in `PROJECT\STEEL_CRACK_AI\models\depth\ml-depth-pro`, weights `BACKUPS\depth_pro.pt`), half precision (fp16) | Free, gives distance in metres from a single photo, no camera calibration needed. |
| AI description / causes / repair text | **Qwen/Qwen3-VL-2B-Instruct**, 4-bit (NF4, bitsandbytes 0.50.2), transformers 5.27.0, accelerate 1.16.0 | The smallest Qwen3 vision-language model; in 4-bit it uses only 1.73 GB of graphics memory; free licence; runs locally. |
| Document search (RAG) | **intfloat/e5-small-v2** embeddings (sentence-transformers 6.3.0, on the CPU) + **FAISS** 1.16.1 (IndexFlatIP) | Small, accurate, free; runs on the processor so the graphics card stays free. |
| Web app | **Gradio** 6.33.0 | Builds a web page from Python; runs only on this laptop. |
| Database | **SQLite** 3.50.4 (built into Python) | No server needed; one file. |
| PDF reports | **Microsoft Edge** (headless print-to-PDF) | Already installed with Windows; free. |
| Video writing | imageio-ffmpeg 0.8.2 (H.264) | Makes overlay videos that play in all browsers. |
| Charts and tables | matplotlib 3.11.2, pandas 3.1.2 | Timeline chart, depth map, tables. |
| Core | Python 3.14.3, PyTorch 2.15.0+cu132 (CUDA), OpenCV 5.1.0, NumPy 2.5.4, timm 1.0.32 | Standard free tools for AI on an NVIDIA graphics card. |
| Screenshots (testing only) | Playwright 1.66.0 with the installed Edge | Automatic screenshots of the app. |

Everything is free and runs locally. No paid services, no cloud and no internet connection are needed while the app is used (the internet was only needed once to download the models and documents).

---

## 9. Hardware and software setup

### 9.1 Laptop used

| Item | Value |
|---|---|
| Processor | 12th Gen Intel Core i7-12700H |
| Memory (RAM) | 15.7 GB (usable) |
| Graphics card | NVIDIA GeForce RTX 3050 Ti Laptop GPU, **4 GB** memory (VRAM) |
| Drive C: | 183 GB in total, **very little free** (between 0.2 and 5.5 GB during the project) |
| Drive D: | 313.5 GB in total, about 205 GB free |
| System | Windows 11 Home, PowerShell 5.1, VS Code |

Because C: is almost full, the large model files and the app data are kept on D:.

### 9.2 Project folder structure

```text
STEEL_CRACK_AI\
├── start_app.bat          double-click to start the web app
├── CLAUDE.md              detailed progress notes of all work
├── README_APP.md          short guide to the web app
├── README_PIPELINE.md     how to run the command-line pipeline
├── app\                   the web app (Gradio) and its settings
├── pipeline\              shared AI code + scripts for Parts 1-6
├── DATASET\               Train / Validation / Test images, masks, edges (read only)
├── PROJECT\STEEL_CRACK_AI\
│   ├── checkpoints\protected_baseline\   the protected YOLO models (never changed)
│   ├── checkpoints\experiment2\          fine-tuned test model (not used by the app)
│   ├── models\depth\ml-depth-pro\        Depth Pro source code
│   ├── config\, recovery_records\        original training settings and results
├── rag_documents\         the 14 free documents used by RAG
├── results\               all results: YOLO evaluation, depth, VLM, RAG index, reports, tests
├── restored_from_backups\ useful small files taken out of the old backup zips
├── runs\                  output of the very first YOLO test (kept as a record)
├── BACKUPS\               all backup zips + depth_pro.pt (never changed, only added to)
├── docs\                  this guide (MD, DOCX, PDF) and its images
└── .venv\                 the Python environment with all packages (4.6 GB)
```

### 9.3 Main code files

| File | Purpose |
|---|---|
| `app\app.py` | The web page: tabs, buttons, tables |
| `app\worker.py` | Runs one analysis in a separate program (frees all memory afterwards) |
| `app\analysis.py` | The analysis: YOLO > Depth Pro > RAG > Qwen > fact-check > report |
| `app\severity.py`, `app\severity_rules.json` | Rule-based severity |
| `app\fact_check.py`, `app\fact_rules.json` | Fact-check rules |
| `app\report.py` | HTML and PDF reports |
| `app\storage.py` | SQLite database and report folders |
| `app\config.json` | All app settings (Appendix 22.2) |
| `pipeline\common.py` | Shared code: YOLO, Depth Pro, depth statistics, colour maps, model storage on D: |
| `pipeline\vlm_module.py`, `pipeline\rag_module.py` | Qwen3-VL and RAG |
| `pipeline\run_pipeline.py` | Command-line pipeline (no web page) |
| `pipeline\part1_yolo_eval.py` ... `part6_backup.py` | Scripts of the six project parts |
| `pipeline\improve_detection.py`, `finetune_yolo.py`, `make_yolo_trainset.py` | Model-improvement experiments |

### 9.4 Where models and data are stored

| Folder | Contents | Size |
|---|---|---|
| `D:\STEEL_CRACK_AI_models\hf_cache` | Downloaded models (Qwen3-VL-2B original, e5-small-v2) | 4.10 GB |
| `D:\STEEL_CRACK_AI_models\Qwen3-VL-2B-Instruct-sharded` | Qwen split into 8 files of about 500 MB (loads reliably with a small Windows page file) | 3.97 GB |
| `D:\STEEL_CRACK_AI_models\yolo_trainval` | YOLO-format copy of Train/Validation (for fine-tuning) | 0.79 GB |
| `D:\STEEL_CRACK_AI_models\runs` | Fine-tuning logs | 0.03 GB |
| `D:\STEEL_CRACK_AI_data` | App database and reports (Section 6) | 0.14 GB |
| `BACKUPS\depth_pro.pt` | Depth Pro weights (read in place) | 1.9 GB |

### 9.5 How to install on a new computer (step by step)

You need: Windows 10/11, an NVIDIA graphics card with at least 4 GB memory (the setup was only tested with this kind of card), about 20 GB free disk space, and an internet connection for the first setup.

1. **Copy the project folder** (or unzip `BACKUPS\STEEL_CRACK_AI_APP_BACKUP_2026-12-11.zip`), plus `DATASET`, `PROJECT\STEEL_CRACK_AI` and `BACKUPS\depth_pro.pt`, which are not inside that zip.
2. **Install Python 3.14** from python.org.
3. Open PowerShell in the project folder and create the environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install ultralytics timm pillow-heif transformers accelerate bitsandbytes sentence-transformers faiss-cpu pypdf gradio pandas imageio-ffmpeg matplotlib psutil
```

(The versions used on this laptop are listed in Section 8. Pick the PyTorch download that matches your graphics card's CUDA version.)

4. **Choose where models are stored** (a drive with space). Either create `D:\STEEL_CRACK_AI_models`, or set a different folder before the first run:

```powershell
$env:STEEL_CRACK_MODEL_CACHE = "X:\some\folder\hf_cache"
```

5. **Download the models and build the RAG index.** The first command builds the index and answers a test question, which downloads e5-small-v2 (about 130 MB) and Qwen3-VL-2B (about 4.3 GB); the second makes the split Qwen copy:

```powershell
.\.venv\Scripts\python.exe pipeline\part4_rag.py
.\.venv\Scripts\python.exe pipeline\make_qwen_shards.py
```

6. Check that Microsoft Edge is installed (for PDFs).
7. If drive D: does not exist, change `data_dir` in `app\config.json` (or the app uses `app_data` in the project folder).
8. Double-click `start_app.bat`.

---

## 10. Dataset

The dataset is in `DATASET\` and was restored from `BACKUPS\STEEL_CRACK_AI_DATASET_BACKUP.zip`. The file counts were checked and match the original records.

| Split | Images | Masks | Edges | Used for |
|---|---|---|---|---|
| Train | 3,300 | 3,300 | 3,300 | Training the YOLO model |
| Validation | 525 | 525 | 525 | Choosing settings (confidence threshold etc.) |
| Test | 530 | 530 | 530 | Final, independent measurement |
| **Total** | **4,355** | **4,355** | **4,355** | 13,065 PNG files |

**Format.** All files are PNG pictures of **512 x 512 pixels**. A **mask** is a black-and-white picture of the same size where white (value 255) marks crack pixels and black (0) is background. The **edges** pictures are black-and-white outline maps; they are kept but not used by YOLO.

**Conversion for YOLO.** YOLO needs each crack as a polygon (a list of outline points) in a text file. The script `pipeline\part1_yolo_eval.py` converts masks: every separate white region becomes one crack polygon; regions smaller than 10 pixels are ignored. The Test split gave **1,701 crack polygons in 530 images**. The same conversion (`pipeline\make_yolo_trainset.py`) gave 13,747 polygons for Train and 2,163 for Validation. The originals in `DATASET\` are never changed; the converted copies are separate.

---

## 11. Crack detection (YOLO11)

### 11.1 How the model works (simple explanation)

YOLO ("You Only Look Once") is a neural network that looks at the whole picture once and finds objects. The **segmentation** version (YOLO11n-seg) does not only draw a box around each crack, it also colours the exact crack pixels (the **mask**). For each crack it gives a **confidence** between 0 and 1 (how sure it is). The app keeps cracks with confidence at least **0.25**.

From the mask, the app measures for each crack: location in the picture (for example "bottom-left"), orientation (horizontal / vertical / diagonal), approximate length and mean width in pixels, and area in pixels.

### 11.2 Training settings of the original model

From `PROJECT\STEEL_CRACK_AI\recovery_records\` (the model was trained earlier on Google Colab; it was **not** retrained in this project):

| Setting | Value |
|---|---|
| Model | YOLO11n-seg |
| Image size | 640 |
| Epochs (passes over the training data) | 40 |
| Batch size | 8 |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0005 |
| Hardware | Tesla T4 (Colab), about 114 s per epoch, 4,546 s in total |
| Labels | polygons reconstructed from the masks |

Validation results recorded at that time (525 images, pixel level):

| Confidence | Precision | Recall | IoU | F1 |
|---|---|---|---|---|
| 0.05 | 0.769 | 0.903 | 0.710 | 0.831 |
| 0.10 | 0.799 | 0.895 | 0.730 | 0.844 |
| 0.15 | 0.815 | 0.886 | 0.738 | 0.849 |
| 0.20 | 0.823 | 0.872 | 0.735 | 0.847 |
| 0.25 | 0.815 | 0.862 | 0.721 | 0.838 |

### 11.3 Test results (530 Test images)

Measured in Part 1 (`results\yolo_eval\metrics.json`):

**Pixel level (confidence 0.25) - the main result:**

| Precision | Recall | IoU | F1 |
|---|---|---|---|
| **0.858** | **0.876** | **0.765** | **0.867** |

- **Precision 0.858**: of all pixels the model called "crack", 85.8 % really are crack.
- **Recall 0.876**: of all real crack pixels, the model found 87.6 %.
- **IoU 0.765**: the overlap between predicted and real crack area, divided by their combined area.
- **F1 0.867**: a single score that balances precision and recall.

**Instance level (each crack as one object):**

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.616 | 0.503 | 0.515 | 0.310 |
| Mask | 0.689 | 0.497 | 0.546 | 0.254 |

**Why the pixel scores are the fairer measure for cracks.** Instance scores count whole cracks: a predicted crack only counts as correct if it overlaps one real crack well enough. Cracks are long and thin and often have gaps. The model frequently splits one crack into several pieces, or joins two, differently from the hand-made masks. Every such difference is counted as a miss plus a false alarm, even when almost every crack pixel is correct. The pixel scores measure what matters for inspection: is the crack area found and outlined correctly?

**Why "99.6 % pixel accuracy" is misleading.** The earlier independent test record (`recovery_records\test\independent_test_metrics.json`, confidence 0.15) also lists a pixel accuracy of 0.9962. Accuracy counts all correct pixels, including background. In the Test images only 1,922,044 of about 138.9 million pixels (1.4 %) are crack pixels. A "model" that never finds any crack would already score about 98.6 % accuracy. Accuracy therefore says almost nothing about crack finding and is **not** used as a result in this project. (The same record gives IoU 0.766 and F1 0.868 at confidence 0.15, which agrees with the measurements above.)

### 11.4 Example comparison images

In the pictures below: green = the real crack (ground truth), red = the model's prediction; in the last panel green = correctly found, red = extra, blue = missed.

![Test image 000001: the model finds the thin crack but misses the wide, dark lower-right part](images/yolo_compare_000001.png)

![Test image 000397](images/yolo_compare_000397.png)

### 11.5 Improvement attempts and why the protected model is still used

**1. Confidence threshold and joining broken pieces.** `pipeline\improve_detection.py` tried 7 confidence values (0.10-0.40) and 5 "merge gaps" (0-9 pixels; small gaps between pieces are closed). The best setting was **chosen on Validation** and then **measured on Test** (choosing on Test would make Test look better than it really is).

| Setting | Val IoU | Val F1 | Test IoU | Test F1 | Test precision | Test recall |
|---|---|---|---|---|---|---|
| Current app setting (conf 0.25, no merge) | 0.7326 | 0.8456 | 0.7652 | 0.8670 | 0.8577 | 0.8765 |
| Best on Validation (conf 0.15, 3 px merge) | 0.7381 | 0.8493 | 0.7662 | 0.8676 | 0.8420 | 0.8948 |

Change on Test: IoU +0.0010, F1 +0.0006 - too small to matter.

**2. Fine-tuning (experiment2).** A **copy** of the protected model was trained for 20 more epochs (AdamW, learning rate 0.0002, batch 8, 40 minutes on the RTX 3050 Ti; `pipeline\finetune_yolo.py`). The protected files were not changed.

| Model | Val IoU | Val F1 | Test IoU | Test F1 | Test precision | Test recall |
|---|---|---|---|---|---|---|
| Protected experiment1 (used by the app) | 0.7326 | 0.8456 | 0.7652 | 0.8670 | 0.8577 | 0.8765 |
| Fine-tuned experiment2 | 0.7497 | 0.8570 | 0.7685 | 0.8691 | 0.8631 | 0.8753 |
| Change | +0.0171 | +0.0114 | +0.0033 | +0.0021 | +0.0054 | -0.0012 |

**Decision rule** (set before the experiments): a new model or setting is used only if it is clearly better on Test - IoU at least +0.005 **and** F1 at least +0.003. Neither attempt reached this, so **the app keeps the protected model with confidence 0.25 and no merging**. The fine-tuned model is saved in `PROJECT\STEEL_CRACK_AI\checkpoints\experiment2\experiment2_best.pt` and can be tried by changing `yolo_checkpoint` in `app\config.json`. Details: `results\model_comparison.md`.

---

## 12. Depth estimation (Depth Pro)

### 12.1 What it measures - and what it does NOT measure

Depth Pro looks at a single photo and estimates, for every pixel, the **distance from the camera to the visible surface** in metres.

> **Important:** Depth Pro estimates camera-to-surface distance, **NOT** the physical depth of the crack into the steel. Real crack depth needs calibration or NDT (for example ultrasonic testing).

Also, the absolute metres are uncertain, because the camera's focal length is unknown (Depth Pro guesses it; for 000001 it guessed about 1,220 pixels).

### 12.2 Crack versus surrounding surface

The app compares the depth values **inside the crack** with a **ring of surrounding surface** (the crack mask widened by 31 x 31 pixels, minus the crack itself). It reports minimum, mean, median and maximum of both, the difference of the medians and a "robust z-score" (the difference divided by the normal spread of the surrounding values). A small z-score means "no meaningful difference".

Example, Test image 000001 (from the app report `SCR-20261211-162349-ED0C`):

| Region | Pixels | Min (m) | Mean (m) | Median (m) | Max (m) |
|---|---|---|---|---|---|
| Inside crack | 2,077 | 1.7966 | 1.9218 | 1.9333 | 2.0131 |
| Surrounding surface | 13,219 | 1.7887 | 1.9019 | 1.9076 | 2.0231 |

Difference 25.7 mm, robust z = 0.289 → **no meaningful difference**. The depth map is a smooth tilt (the camera looked at the surface at an angle); the crack is not visible in it. This is expected: a camera cannot see into a narrow crack.

![Depth Pro distance map for 000001 (light = near, dark = far; orange line = crack)](images/depth_map_000001.png)

### 12.3 Memory optimisations for the 4 GB graphics card

| Problem | Fix | Effect (measured) |
|---|---|---|
| Building the model needed about 7.6 GB of memory | The model "skeleton" is created without memory (PyTorch "meta" device) and the half-precision weights from `BACKUPS\depth_pro.pt` are loaded straight onto the graphics card | Loading peak 3.7 GB; about 7 s per image (before: about 16 s) |
| All 35 image tiles went through the network at once | Tiles are processed 7 at a time and joined afterwards | Same result (within 3 mm) with less graphics memory |
| Unused graphics memory was kept between steps | The memory cache is emptied after each big step | Reserved memory 5.0 → 4.3 GB |
| On Windows, graphics memory also counts against system memory | Each analysis runs in its own worker program (`app\worker.py`); the main app never loads PyTorch (0.6 GB) | Memory is always given back after an analysis, even after an error |

Measured peak graphics memory during Depth Pro: **3.69 GB**. If the graphics card runs out of memory, Depth Pro automatically switches to the processor (slower).

---

## 13. Severity

### 13.1 Rule-based severity method

The severity is calculated by **fixed rules** from the YOLO measurements - not by the AI. Each measurement gives points (the highest threshold reached counts); the points are added up. Sizes are scaled to a 512-pixel short side, so small and large pictures are treated alike. Settings: `app\severity_rules.json`, version "1.0 (calibrated 11 Dec 2026)".

| Measurement | 1 point | 2 points | 3 points |
|---|---|---|---|
| Number of cracks | ≥ 3 | ≥ 6 | ≥ 10 |
| Longest crack (% of image diagonal) | ≥ 25 % | ≥ 50 % | ≥ 70 % |
| Widest crack (mean width, px at 512 scale) | ≥ 9 | ≥ 14 | ≥ 22 |
| Total crack area (% of image) | ≥ 1 % | ≥ 2 % | ≥ 4 % |
| Branch points (places where a crack splits) | ≥ 1 | ≥ 3 | ≥ 6 |

| Level | Total points |
|---|---|
| Low | 0 - 3 |
| Medium | 4 - 6 |
| High | 7 - 9 |
| Critical | 10 or more |

**Override:** a crack with a mean width of 30 px or more (at 512-px scale) is always at least **High**. If no crack is found, the level is **None**. Every report contains a table showing the value, thresholds and points for each measurement.

![Part of a report: crack statistics, how the severity was calculated, and the depth comparison](images/report_severity_depth.png)

### 13.2 Distribution on the 530 Test images

The thresholds were chosen so that the levels spread sensibly over the Test images (`results\app\severity_calibration.md`):

| Level | Images | Share |
|---|---|---|
| None (no crack found by YOLO) | 5 | 0.9 % |
| Low | 259 | 48.9 % |
| Medium | 219 | 41.3 % |
| High | 42 | 7.9 % |
| Critical | 5 | 0.9 % |

### 13.3 Why Qwen's opinion is separate and the human decides

Qwen3-VL also gives a severity, but it is a small language model: in the tests it said "Medium" for almost every image. Its opinion is therefore shown **separately**, labelled "AI visual opinion", and never replaces the rule-based level. Neither the rules nor the AI know the load, material, location or importance of the part. That is why the **human reviewer sets the FINAL severity**.

---

## 14. AI information (Qwen3-VL + RAG)

### 14.1 How the text is produced

1. **RAG search** (RAG = Retrieval-Augmented Generation: the AI is given passages found in real documents, so it does not have to rely on memory). Two questions are built from the YOLO numbers: one about **causes**, one about **inspection and repair**. Each searches its own group of documents and returns the **6** best passages (`rag_hits_per_question`), at most one per page.
2. **Description.** Qwen3-VL receives the original image, the red crack overlay and the YOLO numbers, and describes location, shape, size, orientation and an opinion on severity.
3. **Likely causes.** Qwen receives the most severe image and the 6 cause passages, and lists possible causes (fatigue, corrosion, stress corrosion, overload, thermal, welding, manufacturing ...), each with a source number. They are labelled **"AI-suggested possible causes - needs expert confirmation"**.
4. **Repair guidance.** Qwen receives the 6 inspection/repair passages and writes three parts: *Inspection to confirm*, *Repair options*, *Safety steps*, each step with a source number. A step without a source is marked "(no source - check)". The sentence "A qualified inspector or engineer must confirm the method and acceptance criteria." is always added.
5. **Fact-check** (14.3) runs on all three texts.

Qwen3-VL-2B runs in 4-bit; measured: about 10 s to load, about 15 s per answer, peak graphics memory 1.73 GB.

![Report section: likely causes with sources (document, page, match score)](images/report_causes.png)

### 14.2 RAG documents

All documents are free and stored in `rag_documents\` (list from `results\rag\sources.md`):

| Document | Publisher | Group | Chunks |
|---|---|---|---|
| Non-destructive Testing (Training Course Series 26) | IAEA | inspection/repair | 160 |
| Best Practice for the Procurement and Conduct of NDT | UK Health and Safety Executive | inspection/repair | 53 |
| Non-Destructive Testing of Metals (brochure) | Bureau of Indian Standards | inspection/repair | 12 |
| Manual for Repair and Retrofit of Fatigue Cracks in Steel Bridges (FHWA-IF-13-020) | US Federal Highway Administration | both | 229 |
| Design and Evaluation of Steel Bridges for Fatigue and Fracture (FHWA-NHI-16-016) | US Federal Highway Administration | causes | 612 |
| Stress Corrosion Cracking Control Measures (NBS Monograph 156) | US NIST / NBS | causes | 280 |
| Stress-Corrosion Cracking in Metals (NASA SP-8082) | NASA | causes | 62 |
| Welding defect | Wikipedia (CC BY-SA 4.0) | causes | 14 |
| Fatigue (material) | Wikipedia (CC BY-SA 4.0) | causes | 36 |
| Stress corrosion cracking | Wikipedia (CC BY-SA 4.0) | causes | 11 |
| Hydrogen embrittlement | Wikipedia (CC BY-SA 4.0) | causes | 19 |
| ISO 17637:2016 Visual testing of fusion-welded joints (short project summary) | ISO | inspection/repair | 1 |
| ASTM E709-21 Magnetic particle testing (short project summary) | ASTM | inspection/repair | 1 |
| ASTM E165/E165M-23 Liquid penetrant testing (short project summary) | ASTM | inspection/repair | 1 |

The full ISO and ASTM standards are paid documents and are **not** included; only short summary notes written earlier in the project are used.

**Settings:** embedding model `intfloat/e5-small-v2` on the processor; FAISS IndexFlatIP (cosine similarity); chunks of **220 words with 40 words overlap**, made per PDF page so every passage can be cited with document and page; **1,491 chunks** in total; index in `results\rag\index\`.

### 14.3 Fact-check rules

Small AI models sometimes write confident but wrong statements. The fact-check (`app\fact_check.py`) looks at each sentence and applies the rules in `app\fact_rules.json`. A rule fires when all its "must contain" patterns match and none of its "must not contain" patterns match. It then either **replaces** the sentence with a correct statement (keeping the source numbers, marked "✔fact-checked") or **adds a note**. All corrections are listed in the report.

| Rule | What it ensures |
|---|---|
| PT_MT_NO_DEPTH | Dye/liquid penetrant (PT) and magnetic particle (MT/MPI) testing only show surface or near-surface cracks. They do NOT measure crack depth. |
| PHOTO_NO_DEPTH | A photo, YOLO or Depth Pro cannot measure how deep a crack goes into the steel. |
| MT_FERROMAGNETIC_ONLY | Magnetic particle testing works only on ferromagnetic materials (e.g. carbon steel), not on austenitic stainless steel or aluminium. |
| NO_MM_FROM_PHOTO | Real sizes in mm cannot be known from the photo without a scale or calibration. |
| NO_FITNESS_VERDICT | The AI must not decide that a part is safe, acceptable or needs no repair. |
| VISUAL_NO_SUBSURFACE | Visual inspection and photos only show the surface; they cannot confirm internal defects. |

**Example** (a real sentence written by Qwen in a test report, and what the fact-check turns it into):

- *Before:* "A qualified inspector should confirm the presence of this crack using a non-destructive testing method such as a penetrant inspection or a visual ultrasonic scan to verify its depth and extent."
- *After:* "Dye/liquid penetrant and magnetic particle testing show where a crack is on (or, for magnetic particle, just below) the surface, but they do not measure crack depth; depth needs ultrasonic testing (UT) or a similar method. ✔fact-checked"

![Report section: inspection and repair guidance with sources and fact-check](images/report_repair.png)

---

## 15. The web application - user manual

The app has five tabs: **Upload & Analyse | Review & Verify | History | Dashboard | About**.

### 15.1 Upload & Analyse

1. Drag an image or video onto the upload box, or click it to browse.
2. A green message ("Image ready" / "Video ready") and a preview appear. For a video, choose the **frames per second** (0.5-5, default 1).
3. Press **Analyse**. A progress bar shows each step ("Loading the crack detector", "Estimating camera distance with Depth Pro", "Searching the technical documents", "Qwen: describing ...", "Saving the report").
4. When it finishes you see: the report ID, number of cracks, rule-based severity, AI opinion, status and processing time; the crack overlay and depth map; the crack table; download buttons (HTML, PDF and, for videos, the overlay video); and a full report preview.

If no crack is found, a yellow box says **"No crack was detected"**; the report is still saved and can be verified.

![Upload & Analyse after analysing Test image 000397](images/app_2_upload_result.png)

**Image versus video.** An image gives one item. A video gives a timeline chart and a table of all checked frames, an overlay video (red cracks, time, crack count and severity written on each frame), and the 3 most severe frames as items, each with its own overlay, depth map and AI description. The overall severity of a video is the worst level among its frames; the crack count is the highest number seen in one frame.

![Top of a video report: summary, status and timeline](images/report_video_top.png)

### 15.2 Review & Verify

1. Choose a report in **"Choose a report (pending first)"** (press **Refresh list** if a new one is missing). The report appears on the left.
2. Type the reviewer's **Name** and **Role** (both required).
3. For each of the six sections (Crack detection, Depth, Rule-based severity, Description, Likely causes, Repair guidance) choose **Correct / Partly correct / Incorrect**.
4. Edit the AI text if needed (description, likely causes, repair guidance). The AI original is always kept.
5. Choose the **FINAL severity** and write comments if useful.
6. Press one of the buttons:

| Button | Result | Rules |
|---|---|---|
| ✔ APPROVE | Status **VERIFIED**; reviewer name and date appear on the HTML and PDF | All six sections must be rated and a final severity chosen |
| ✖ REJECT | Status **REJECTED** | The report can be reviewed again later |
| ↻ NEEDS RE-INSPECTION | Status **NEEDS RE-INSPECTION** | For cases where the surface must be inspected again on site |

The HTML and PDF are rebuilt immediately after every decision.

![Review & Verify tab](images/app_3_review.png)

### 15.3 History

Search by report ID, file name or reviewer; filter by status, severity and date (YYYY-MM-DD). Click a row (or choose it in the list) and press **Open** to see the report and its downloads, or **Review / re-review** to jump to the Review tab with that report selected.

![History tab](images/app_4_history.png)

### 15.4 Dashboard

Shows total inspections, total cracks, number of images and videos, counts per status (Verified, Pending, Rejected, Needs re-inspection), a bar chart per severity (final severity if reviewed, otherwise rule-based) and the free disk space. Press **Refresh** to update.

![Dashboard tab](images/app_5_dashboard.png)

### 15.5 About

Explains how the system works, the severity rule table, the fact-check rules, where data is stored and the limitations.

![About tab](images/app_6_about.png)

### 15.6 Downloading reports

After an analysis, in Review & Verify, or in History after **Open**, click **report.html** or **report.pdf** in the download box. The HTML opens in any browser and contains all images; the PDF is for printing and sending. Both files are also in the report folder `D:\STEEL_CRACK_AI_data\reports\<report ID>\`.

![Top of an image report (VERIFIED): status, summary, images and crack table](images/report_top.png)

---

## 16. Human verification and data storage

### 16.1 What is saved

| Item | Where |
|---|---|
| The AI's original results and text (never overwritten) | `ai_record.json` in the report folder and column `ai_json` in the database |
| The latest human version (edited text, final severity) | `human_record.json` and column `human_json` |
| **Every** review: reviewer name and role, decision, final severity, section ratings, edited text, comments, date and time | Table `reviews` (a re-reviewed report keeps all its reviews) |
| Current status, reviewer and review date | Table `reports` |
| Report files | `report.html`, `report.pdf` (rebuilt after each review) |

Status flow: **PENDING HUMAN VERIFICATION** → APPROVE → **VERIFIED**; REJECT → **REJECTED**; NEEDS RE-INSPECTION → **NEEDS RE-INSPECTION**. Rejected or re-inspection reports can be reviewed again. Only APPROVE makes a report VERIFIED.

![Report sections: human verification history and limitations](images/report_verification_limits.png)

### 16.2 Database and folder layout

```text
D:\STEEL_CRACK_AI_data\
├── steel_crack_app.db         SQLite database
│     table reports: id, created_at, file_name, media_type, crack_count,
│                    rule_severity, ai_severity, final_severity, status,
│                    reviewer, reviewer_role, reviewed_at, folder, ai_json, human_json
│     table reviews: id, report_id, created_at, reviewer_name, reviewer_role,
│                    decision, final_severity, section_ratings, edited_json, comments
├── reports\SCR-YYYYMMDD-HHMMSS-XXXX\
│     upload.<ext>              the uploaded file
│     item1_original.png, item1_overlay.png, item1_mask.png
│     item1_depth.png, item1_depth.npy   (depth map picture and values)
│     timeline.png, overlay_video.mp4    (videos only; up to 3 items)
│     ai_record.json, human_record.json
│     report.html, report.pdf
└── tmp\                        temporary upload copies
```

---

## 17. Testing

### 17.1 End-to-end test: 28 passed, 0 failed

`app\test_app_flow.py` drives the running app exactly as a user would (through its web interface) and writes `results\app_tests\test_results.md`. Last run on 11 December 2026: **28 passed, 0 failed**.

| Area | What was tested |
|---|---|
| Upload checks | A .txt file is refused; a 130-second video is refused with the length message; the 18-second video is accepted |
| Analyses | 000001.png (79 s), test_000265.jpg (69 s), 000397.png (58 s), no_crack_crop.png (7 s, "No crack detected"), test_video_18s.mp4 (104 s: 18 frames, 12 with cracks, 3 top frames, overlay video) |
| Reports | HTML and PDF exist for all 5; status PENDING HUMAN VERIFICATION; rule severity Low / Low / High / None / High; AI opinion Medium for all reports with cracks |
| Verification | Approve without name/role is refused; approve with edits → VERIFIED; reject → REJECTED, then re-reviewed and approved by a second reviewer; video → NEEDS RE-INSPECTION; AI original and human text both stored; both reviews kept; PDF shows VERIFIED and the reviewer's name |
| History and dashboard | 13 reports listed; filter VERIFIED = 3; search "000397" = 2; re-open a report with downloads; dashboard renders |

Other checks: the command-line pipeline `pipeline\run_pipeline.py` still works after the app was added (000265, 50 s); screenshots of all tabs were taken and layout problems fixed (`results\app_tests\screenshots\`).

### 17.2 Test inputs

| File | What it is |
|---|---|
| `DATASET\Test\images\000001.png`, `000397.png` | Test images (4 cracks, rule severity Low; 1 wide crack, High) |
| `results\app_tests\test_000265.jpg` | Test image 000265 saved as JPG (to test the .jpg path) |
| `results\app_tests\no_crack_crop.png` | A crack-free area of 000001, enlarged to 512 px |
| `results\app_tests\test_video_18s.mp4` | An 18-second, 640 x 480, 15 fps video made from Test images (slow zoom; the last clip has no crack) |
| `results\app_tests\too_long_130s.mp4` | A 130-second video (to test the length limit) |
| `results\app_tests\not_an_image.txt` | A text file (to test the file-type check) |

Scripts: `app\make_test_inputs.py` (creates the test files), `app\test_app_flow.py` (the test), `app\take_screenshots.py` (screenshots).

---

## 18. Limitations

- **Depth Pro is not crack depth.** It estimates camera-to-surface distance. Real crack depth needs calibration or NDT, for example ultrasonic testing.
- **Sizes are in pixels, not millimetres.** Real sizes need a scale in the photo (for example a ruler) or a calibrated camera.
- **The detector can make mistakes.** It can miss faint, wide or dark cracks (see example 000001) and can mistake scratches, stains or edges for cracks. Always look at the red overlay.
- **The small AI model (Qwen3-VL-2B) is limited.** It often says "Medium" for every image, its location words sometimes differ from YOLO's, and its descriptions and causes can be wrong or generic even after the fact-check.
- **Some RAG sources are general.** Four sources are Wikipedia articles and two FHWA manuals are written for steel bridges; the ISO/ASTM standards are only short summaries.
- **Tested mainly on dataset images.** The system has not yet been tested on real field photos or videos from inspections.
- **The rule-based severity only uses image measurements.** It does not know the load, material, location or importance of the part.
- **Screening tool only.** This is not a certified inspection, and it gives **no pass/fail decisions**. A qualified inspector must confirm everything.

---

## 19. Troubleshooting

| Problem | Cause | What to do |
|---|---|---|
| **Low disk space on C:** (yellow warning; C: below 3 GB) | Windows uses C: for its page file (extra memory); when memory is short Windows enlarges it (on 11 Dec it grew from 7.1 to 11.8 GB, leaving C: with 0.2 GB) | Empty the Recycle Bin, remove large downloads, restart the laptop (the page file shrinks again). Keep at least 3 GB free on C:. |
| **"The paging file is too small" (error 1455)** | Not enough free memory + page file space | Close other programs, free space on C:, restart. The app already uses the split Qwen copy to avoid this. |
| **"The computer ran out of memory (RAM)"** or **"The analysis stopped unexpectedly"** | Other programs use too much memory (on this laptop they used about 13 GB) | Close browser tabs and other programs, then press Analyse again. |
| **"The graphics card ran out of memory"** | Another program uses the graphics card | Close games, video editors or other AI tools; try a smaller image or shorter video. |
| **App not opening** in the browser | Browser did not open automatically, or the app stopped | Type http://127.0.0.1:7860; check the black window for errors (Section 5.7). |
| **Port 7860 in use** | The app is already running | Use the existing window, or close it and start again, or change `server_port` (Section 5.7). |
| **".venv was not found"** | Python environment missing | Re-create it (Section 9.5). |
| **Model download problems** (first setup only) | No internet, or no space on the model drive | Make sure D: (or the folder in `STEEL_CRACK_MODEL_CACHE`) has at least 10 GB free and the internet works, then run the setup steps again (Section 9.5). After setup no internet is needed. |
| **"This video is ... seconds long. The limit is 120 seconds"** | Video longer than `max_video_seconds` | Cut the video shorter (Section 7.2), or raise the limit (Section 7.8). |
| **"The file is larger than 500 MB"** | File larger than `max_upload_mb` | Use a shorter or smaller video, or a lower recording resolution. |
| **Upload rejected - "files are not supported" / "Invalid file type"** | Wrong file type | Use .jpg, .jpeg, .png, .bmp (images) or .mp4, .avi, .mov, .mkv (videos). |
| **Video preview does not play** | The browser cannot play .avi/.mov/.mkv | Nothing to do - the analysis still works. |
| **Storage full** ("The disk is full" or data-drive warning) | No space on D: | Back up and then remove old reports, empty `tmp` (Section 6.6), or move `data_dir` to a bigger drive (Section 6.1). |
| **PDF not created** | Microsoft Edge missing or blocked | Check that Edge is installed; the HTML report is still available. |

---

## 20. Backups and safety

### 20.1 Protected checkpoints

The original YOLO models in `PROJECT\STEEL_CRACK_AI\checkpoints\protected_baseline\` are never changed, renamed, moved or retrained. Their SHA-256 fingerprints (a unique code that changes if even one byte changes) were checked again at the end of the work on 11 December 2026 and both **match**:

| File | Size | SHA-256 |
|---|---|---|
| experiment1_best_protected.pt | 6,036,900 bytes | D364B99E80B7EF0ADF7E0EDE3618F732EB6DC88BC0DEEE9DE63023268738E206 |
| experiment1_last_protected.pt | 6,036,900 bytes | E4BA6EB683E32314BDE9F7DAC0517D6080BEB923C7D542F8F61E1D757CD2A1EA |

### 20.2 Backup zips in `BACKUPS\`

Nothing in `BACKUPS\` is ever changed or deleted; new backups are only added.

| File | Size | Contents |
|---|---|---|
| STEEL_CRACK_AI_APP_BACKUP_2026-12-11.zip | 67.1 MB | **Newest.** app\, pipeline\, small result files, rag_documents\, restored files, project config, READMEs, CLAUDE.md, start_app.bat, experiment2 model. 673 files, integrity OK. Made by `app\app_backup.py`. |
| STEEL_CRACK_AI_FINAL_BACKUP_2026-12-11.zip | 30.5 MB | Pipeline (Parts 1-6) code and results, 624 files. Made by `pipeline\part6_backup.py`. |
| STEEL_CRACK_AI_DATASET_BACKUP.zip | 940.7 MB | The dataset (images, masks, edges) |
| STEEL_CRACK_AI_RECOVERY_PACKAGE (1).zip | 54.8 MB | Earlier recovery package incl. protected checkpoints and manifests |
| STEEL_CRACK_AI_NOTEBOOK_RECOVERY.zip and (1) | 37.9 MB each | The earlier Colab notebook (two identical copies) |
| STEEL_CRACK_AI_UPDATED_BACKUP.zip | 17.1 MB | Earlier records incl. checkpoints and the first YOLO inference |
| STEEL_CRACK_AI_TODAY_BACKUP.zip | 17.0 MB | Earlier records incl. checkpoints |
| STEEL_CRACK_AI_YOLO_BACKUP.zip | 10.8 MB | YOLO weights (identical to the protected checkpoints) |
| STEEL_CRACK_AI_PROJECT_FILES_BACKUP.zip | 6.0 MB | Depth Pro source code and training/test records |
| STEEL_CRACK_AI_PROGRESS_BACKUP.zip | 3.4 MB | Earlier validation metrics and depth test |
| depth_pro.pt | 1.9 GB | Depth Pro weights (read in place by the app) |

The new backup zips do **not** contain the DATASET, `.venv`, the model downloads on D:, `depth_pro.pt`, the protected `.pt` files or the app's reports on D:. Back up `D:\STEEL_CRACK_AI_data` separately (Section 6.6).

---

## 21. Future work

1. **Test on real photos and videos** from actual inspections, with different steels, lighting, paint and rust, and measure how well the detector works there.
2. **Better RAG documents**: add official standards and company procedures (if licences allow) so the guidance is more specific than general and bridge-focused documents.
3. **A larger vision-language model** on a computer with a bigger graphics card, for better descriptions and a more useful AI severity opinion.
4. **Real crack depth** by combining the tool with NDT measurements, for example ultrasonic testing, and recording them in the report.

---

## 22. Appendix

### 22.1 Commands

Run in PowerShell in the project folder.

| Task | Command |
|---|---|
| Start the web app | `.\.venv\Scripts\python.exe app\app.py` (or double-click `start_app.bat`) |
| Pipeline on one or more images (no web page) | `.\.venv\Scripts\python.exe pipeline\run_pipeline.py "C:\path\image.png"` |
| YOLO evaluation on Test | `.\.venv\Scripts\python.exe pipeline\part1_yolo_eval.py` |
| Depth Pro on one image | `.\.venv\Scripts\python.exe pipeline\part2_depth.py [image]` |
| Qwen description of one image | `.\.venv\Scripts\python.exe pipeline\part3_vlm.py [image]` |
| Rebuild the RAG index (after adding documents to `rag_documents\`) | `.\.venv\Scripts\python.exe pipeline\part4_rag.py` |
| Check severity thresholds on Test | `.\.venv\Scripts\python.exe app\calibrate_severity.py` |
| End-to-end app test (app must be running) | `.\.venv\Scripts\python.exe app\test_app_flow.py` |
| Screenshots of all tabs (app must be running) | `.\.venv\Scripts\python.exe app\take_screenshots.py` |
| Check protected checkpoints + make app backup | `.\.venv\Scripts\python.exe app\app_backup.py` |

### 22.2 Settings in `app\config.json`

Change a value, save the file and restart the app.

| Setting | Value | What it does |
|---|---|---|
| data_dir | D:\STEEL_CRACK_AI_data | Folder for the database, reports and temporary files |
| data_dir_fallback | app_data | Used (inside the project) if data_dir's drive does not exist |
| server_port | 7860 | Port of the web address http://127.0.0.1:7860 |
| open_browser | true | Open the browser automatically on start |
| image_types | .jpg, .jpeg, .png, .bmp | Allowed image types |
| video_types | .mp4, .avi, .mov, .mkv | Allowed video types |
| max_upload_mb | 500 | Largest allowed upload (MB) |
| max_video_seconds | 120 | Longest allowed video (seconds) |
| video_default_fps | 1.0 | Default frames checked per second |
| video_max_fps | 5.0 | Highest allowed frames per second |
| video_top_frames | 3 | Number of most severe frames sent to Depth Pro and Qwen |
| video_min_gap_seconds | 2.0 | Minimum time between the chosen top frames |
| video_max_side_px | 960 | Video frames are shrunk to this longest side |
| max_image_side_px | 2048 | Images are shrunk to this longest side |
| yolo_confidence | 0.25 | Minimum confidence for a crack to be kept |
| yolo_checkpoint | PROJECT/STEEL_CRACK_AI/checkpoints/protected_baseline/experiment1_best_protected.pt | The YOLO model used (read-only) |
| post_processing.merge_gap_px | 0 | Join crack pieces closer than this (0 = off) |
| rag_hits_per_question | 6 | Document passages given to Qwen per question |
| low_disk_warning_gb | 3.0 | Warn when C: or the data drive has less free space than this (GB) |

### 22.3 Settings in `app\severity_rules.json`

| Setting | Value | What it does |
|---|---|---|
| version | 1.0 (calibrated 11 Dec 2026) | Shown in every report |
| metrics.crack_count.thresholds | [3,1], [6,2], [10,3] | [threshold, points] for the number of cracks |
| metrics.longest_length_pct.thresholds | [25,1], [50,2], [70,3] | Longest crack as % of image diagonal |
| metrics.max_width_px.thresholds | [9,1], [14,2], [22,3] | Widest crack, mean width in px at 512-px scale |
| metrics.total_area_pct.thresholds | [1,1], [2,2], [4,3] | Total crack area as % of image |
| metrics.branch_points.thresholds | [1,1], [3,2], [6,3] | Number of places where a crack splits |
| levels | Low 0, Medium 4, High 7, Critical 10 | Minimum total points for each level |
| overrides | max_width_px ≥ 30 → at least High | A very wide crack is never below High |

### 22.4 Glossary

| Term | Meaning |
|---|---|
| AI | Artificial intelligence: computer programs that learn patterns from examples. |
| Checkpoint | A saved file containing a trained model. |
| Confidence | A number from 0 to 1 showing how sure the model is about a crack. |
| CUDA | NVIDIA's system that lets programs use the graphics card for calculations. |
| Depth Pro | An Apple model that estimates distance from the camera for every pixel of one photo. |
| Embedding | A list of numbers that represents the meaning of a text, used to find similar passages. |
| Epoch | One complete pass over all training images during training. |
| F1 | A single score combining precision and recall (their "harmonic mean"); 1.0 is perfect. |
| FAISS | A free library for fast searching among embeddings. |
| Fine-tuning | Training an existing model a little more on data to adapt it. |
| fp16 / half precision | Storing numbers with 16 bits instead of 32 to save memory. |
| 4-bit (NF4) | Storing model weights with only 4 bits each, so a large model fits in a small graphics card. |
| GPU | Graphics processing unit (graphics card); runs AI models much faster than the processor. |
| Ground truth | The correct answer, here the hand-made crack masks. |
| IoU | Intersection over Union: overlap of predicted and real crack area divided by their combined area; 1.0 is perfect. |
| mAP50, mAP50-95 | Mean average precision: an object-level score; "50" counts a crack as found if it overlaps at least 50 %; "50-95" averages stricter overlaps from 50 % to 95 %. |
| Mask | A black-and-white picture where white pixels mark the crack. |
| NDT | Non-destructive testing: testing a part without damaging it (visual, penetrant, magnetic particle, ultrasonic, radiography...). |
| Page file | Space on drive C: that Windows uses as extra memory. |
| Pixel | One dot of a digital picture. |
| Precision | Of everything the model called crack, the share that really is crack. |
| RAG | Retrieval-Augmented Generation: first search documents, then let the AI answer using the passages found. |
| Recall | Of all real crack pixels, the share the model found. |
| Robust z-score | How unusual a value is compared with the normal spread of the surrounding values. |
| Segmentation | Marking exactly which pixels belong to an object (here: crack). |
| SHA-256 | A fingerprint of a file; it changes if even one byte of the file changes. |
| SQLite | A small database stored in a single file. |
| UT | Ultrasonic testing: uses sound waves to find and size cracks inside the material, including their depth. |
| VLM | Vision-language model: an AI that reads images and writes text about them (here Qwen3-VL). |
| VRAM | The graphics card's own memory (4 GB on this laptop). |
| YOLO | "You Only Look Once": a fast family of object-detection models; YOLO11n-seg is the small segmentation version. |

*End of guide.*
