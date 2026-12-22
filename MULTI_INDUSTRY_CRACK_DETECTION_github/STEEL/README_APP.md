# Steel Crack AI – Web Application

A local web app that runs on this laptop and opens in your browser. No internet, cloud or paid service is
needed after the first setup.

**Flow:** Upload (image or video) → YOLO crack detection → Depth Pro → AI crack information
(description, likely causes, repair guidance) → Report → **Human verification** → Saved in History

---

## 1. Start the app

**Easiest:** double-click **`D:\MULTI_INDUSTRY_CRACK_DETECTION\start_app.bat`** and choose **STEEL** on the start page.
Or double-click `start_app.bat` in the `STEEL` folder.
A black window opens (keep it open) and your browser opens at **http://127.0.0.1:7860**.
Model in use (14 Dec 2026): **experiment7**, confidence 0.25, quick fix ON (big photos are also checked in tiles).
To stop the app, close the black window.

Alternative (PowerShell in the project folder):
```powershell
.\.venv\Scripts\python.exe app\app.py
```

## 2. The tabs

### Upload & Analyse
1. Give the app a picture or video in any of these ways:
   - **Drag it and drop it anywhere on the page** (a blue dashed frame appears). It can come from File Explorer,
     the desktop, or **straight from another website** (drag the picture from the other browser tab).
   - Click the upload box to browse.
   - **Copy** a picture (right-click → "Copy image", or a screenshot) and press **Ctrl+V** in the app.
   - **Paste a link** to a picture/video into the box "…or paste a picture / video link" and press **Load link**.
     A link to a normal web page also works if the page has one main picture. YouTube / Instagram /
     Facebook / TikTok page links do not work — save the file first.
   - Images: practically any type — `.jpg .png .webp .heic/.heif (iPhone) .tif/.tiff .avif .gif .bmp .jp2 .jfif
     .ico .ppm .tga .psd …`; files with an unusual or missing extension are accepted if they really are pictures.
     Animated GIF/WebP: only the **first frame** is checked. Drawings (SVG) and PDFs are not accepted.
   - Videos: `.mp4 .mov .avi .mkv .webm .m4v .wmv .flv .3gp .mpg .ts` (max **2 minutes**).
   - Downloaded links are saved in `STEEL\app_data\tmp\downloads\` (safe to delete).
   - Wrong file types and too-long videos are refused with a message.
2. A preview appears. For videos choose **frames to check per second** (default 1).
3. Press **Analyse**. A progress bar shows each step. Times on this laptop: about **1.5 min per image**,
   **3–5 min per video**.
4. You get: a coloured severity banner with simple advice, summary cards (crack count, longest / widest
   crack in mm, AI opinion, time) and four result tabs:
   - **📏 Measurements** – **estimated real sizes**: length, mean width and area of every crack in mm
     (with a likely range ±30 %), camera-to-surface distance, area shown in the picture, and the surface height
     difference at the crack. How: Depth Pro guesses the camera distance and focal length, so
     1 pixel ≈ distance ÷ focal length on the surface. These are **rough estimates** – for exact sizes put a
     ruler or coin in the photo. The depth of a crack **into** the steel cannot be measured from a photo.
   - **🖼️ Pictures** – cracks marked in red, the depth map and the original.
   - **📋 Crack table** – every crack with ≈ mm and pixel sizes.
   - **📄 Full report** – plus **downloads (HTML + PDF)**; the same measurements are in the report.
   The report is saved with status **PENDING HUMAN VERIFICATION**.
   If no crack is found, the app says so clearly and still saves the report.

For a video, frames are checked at the chosen rate; an overlay video and a timeline are made, and the
**3 most severe frames** (at least 2 s apart) go to Depth Pro and the AI steps (to fit the 4 GB GPU).

### Review & Verify
1. Choose a report (pending reports are listed first). The full report is shown on the left.
2. Type the **reviewer name and role** (required).
3. Rate each section: **Correct / Partly correct / Incorrect**
   (detection, depth, rule-based severity, description, causes, repair guidance) – all are required to approve.
4. Edit the description, causes and repair guidance if needed. **Your version is saved and the AI original is kept.**
5. Choose the **FINAL severity** and add comments.
6. Press **APPROVE**, **REJECT** or **NEEDS RE-INSPECTION**.
   - Only **approved** reports become **VERIFIED** (reviewer name and date are printed on the HTML and PDF).
   - Rejected or re-inspection reports can be reviewed again later; every review is kept.

### History
Search by report ID, file name or reviewer; filter by status, severity and date (YYYY-MM-DD).
Click a row (or choose from the list) → **Open** to view and download it, or **Review / re-review**.

### Dashboard
Total inspections and cracks, images vs videos, Verified / Pending / Rejected / Needs re-inspection counts,
and severity counts. Press **Refresh** after new work.

### About
How the system works, the severity rule, the fact-check rules, where data is stored and the limitations.

## 3. How severity is calculated (rule-based, not by the AI)

From the YOLO numbers, five measurements each give 0–3 points (sizes are scaled to a 512-px image):

| Measurement | 1 point | 2 points | 3 points |
|---|---|---|---|
| Number of cracks | ≥ 3 | ≥ 6 | ≥ 10 |
| Longest crack (% of image diagonal) | ≥ 25 % | ≥ 50 % | ≥ 70 % |
| Widest crack (mean width, px at 512 scale) | ≥ 9 | ≥ 14 | ≥ 22 |
| Total crack area (% of image) | ≥ 1 % | ≥ 2 % | ≥ 4 % |
| Branch points (crack splits) | ≥ 1 | ≥ 3 | ≥ 6 |

Total: **Low** 0–3 · **Medium** 4–6 · **High** 7–9 · **Critical** ≥ 10. A crack with mean width ≥ 30 px is at least High.
On the 530 Test images (experiment7) this gives None 1.5 %, Low 49.1 %, Medium 41.7 %, High 6.6 %, Critical 1.1 %.
Change the numbers in **`app\severity_rules.json`** and restart the app.
Qwen's opinion is shown separately as "AI visual opinion". **The human reviewer sets the final severity.**

## 4. Fact-check
AI text is checked with the rules in **`app\fact_rules.json`**, e.g.: dye penetrant and magnetic particle
testing do **not** measure crack depth; a photo / Depth Pro cannot measure crack depth; magnetic particle
testing works only on ferromagnetic steel; no mm sizes from a photo; the AI may not declare a part "safe".
Every correction is listed in the report. Steps without a document source are marked *(no source — check)*.

## 5. Where data is stored
Set in **`app\config.json`** (`data_dir`), default **`STEEL\app_data\`** (inside the project folder):
- `steel_crack_app.db` – SQLite database (reports + all reviews)
- `reports\<report ID>\` – uploaded file, images, depth maps, overlay video, `ai_record.json` (AI original),
  `human_record.json` (latest human version), `report.html`, `report.pdf`
- `tmp\` – temporary upload files (safe to delete when the app is closed)

Models: `STEEL\models\` (`hf_cache` = embedding model, `Qwen3-VL-2B-Instruct-sharded`, `depth_pro.pt`;
`BACKUPS\depth_pro.pt` is the fall-back). The crack model is set by `yolo_checkpoint` in `app\config.json`.
All datasets, models and licences: see `RESOURCES.md`.

## 6. Settings (`app\config.json`)
Video limit (`max_video_seconds`), default frames per second, number of top frames, YOLO confidence,
YOLO checkpoint, port, and the low-disk warning level.

## 7. Limitations – what a human must check
- **Depth Pro estimates the distance from the camera to the surface. It does NOT measure how deep a crack
  goes into the steel.** Real crack depth needs calibration or NDT such as ultrasonic testing.
- Sizes are measured in **pixels**; the **≈ mm sizes are estimates** (±30 % or more) from Depth Pro's guessed
  camera distance and focal length. Exact millimetres need a scale (e.g. a ruler in the photo) or camera calibration.
- YOLO can miss faint or wide/dark cracks and can mistake scratches, stains or edges for cracks – **check the overlay**.
- Big full-size bridge photos are still hard (Test IoU about 0.2 on CSB full photos) – take close photos of the crack.
- The rule-based severity only uses image measurements; it does not know the load, material or location of the part.
- Qwen3-VL-2B is a small model: descriptions and causes can be wrong or generic, even after the fact-check.
  "Likely causes" are **possible** causes only. Repair guidance comes from general documents (some are bridge-focused).
- This is a **screening tool, not a certified inspection**, and gives **no pass/fail decisions**.
- Only one analysis runs at a time (one GPU). PDF export uses Microsoft Edge (already on Windows).
- Memory: each analysis runs in its own short-lived process (`app\worker.py`), so all model memory is given back
  to Windows afterwards. If you see "ran out of memory", close web-browser tabs and other programs and try again.
  Keep at least 3 GB free on C: (Windows grows its page file there when memory is short).

## 8. Files
| Path | Purpose |
|---|---|
| `app\app.py` | the web app (Gradio) |
| `app\analysis.py` | image/video analysis (reuses `pipeline\`) |
| `app\worker.py` | runs one analysis in a separate process (started by the app) |
| `app\take_screenshots.py` | screenshots of all tabs (needs the app running) |
| `app\app_backup.py` | checks protected checkpoints + creates the app backup zip |
| `app\severity.py`, `app\severity_rules.json` | rule-based severity |
| `app\fact_check.py`, `app\fact_rules.json` | fact-check |
| `app\report.py` | HTML + PDF report |
| `app\storage.py` | SQLite database and files |
| `app\calibrate_severity.py` | check severity thresholds on the Test images |
| `app\make_test_inputs.py`, `app\test_app_flow.py` | test files and the end-to-end test |
| `start_app.bat` | double-click to start |
