# Multi-Industry Crack Detection (STEEL + CONCRETE + SOLAR)

A local crack-inspection helper for Windows that opens in your web browser. You give it a photo or a short video.
It marks the cracks (or, in the SOLAR app, solar-panel defects), estimates their size and severity, explains what it
sees, looks up inspection and repair advice in free technical documents, and makes a report.
**A person must check and approve every report.**

Everything runs on your own laptop with free tools. There is no cloud service and nothing is paid for.
**Study / non-commercial use only** (see [`LICENSE.md`](LICENSE.md)).

| | **STEEL app** | **CONCRETE app** | **SOLAR app** |
|---|---|---|---|
| Use it for | steel structures, bridges, welds, painted steel, weld micro-sections | concrete walls, slabs, dams, pavements, reinforced concrete | solar panels: broken glass, defective panels, dust, bird droppings, snow |
| Model | **experiment7** (YOLO11s-seg, crack masks) | **concrete4** (YOLO11s-seg, crack masks) | **solar2** (YOLO11s detection, boxes, 6 classes) |
| Settings | confidence 0.25, quick fix ON (big photos also checked in tiles) | confidence 0.05 | confidence 0.20 |
| Port | 7860 | 7870 | 7880 |

**How a photo is handled:**

```
Upload photo / video
   → YOLO crack detection (overlay, crack count, length, width, area)
   → rule-based severity (Low / Medium / High / Critical)
   → Depth Pro (camera-to-surface distance → rough mm sizes; NOT crack depth)
   → AI explanation (Qwen3-VL-2B) + advice from documents (RAG: e5-small-v2 + FAISS), each with its source
   → fact-check of the AI text
   → report (HTML + PDF), status PENDING HUMAN VERIFICATION
   → human verification: APPROVE / REJECT / NEEDS RE-INSPECTION → History and Dashboard
```

---

## 1. Team

Department of Computer Science and Engineering, **M. S. Ramaiah University of Applied Sciences (MSRUAS), Bengaluru**

* **Sathyapriya R**
* **Nandan A Naik**
* **Ruthiga M**
* **Yashas S**

**Guide:** Ms. Pallavi R Kumar, Dept. of CSE, MSRUAS Bengaluru

---

## 2. What is in this repository

```
launcher.py, start_app.bat          start page (choose STEEL / CONCRETE / SOLAR)
README.md, LICENSE.md, RESOURCES.md this file, licence note, every dataset / model / document with licence and citation
USER_GUIDE / USER_MANUAL / WORK_RECORD / PROJECT_SUMMARY  (.md)
CLEANUP_LOG_2026-12-16.md           what an earlier cleanup removed
summary_images/, manual_images/     pictures used in the summary and the manual
STEEL/  CONCRETE/  SOLAR/           one folder per app, same layout:
   app/                 the web app (Gradio) + config.json, severity_rules.json, fact_rules.json
   pipeline/            training, evaluation, RAG and AI helper scripts
   PROJECT/<X>_CRACK_AI/checkpoints/<model>/<model>_best.pt   the trained app model
   rag_documents/       shareable documents for the advice search (see section 7)
   results/             small result tables (.md / .csv / .json) and a few example pictures
   docs/                guides and screenshots (STEEL, SOLAR)
   requirements_app.txt, setup_new_laptop.bat / .ps1, start_app.bat, README*, CLAUDE.md (work notes), RESOURCES.md
```

### Where the 3 trained models are

| App | File (already in this repository) | Size | SHA-256 |
|---|---|---|---|
| STEEL | `STEEL/PROJECT/STEEL_CRACK_AI/checkpoints/experiment7/experiment7_best.pt` | 19.6 MB | `2ABC0B6569B4519ECF365A8E42A3A05BAA15FE2463920796B6D4985D08C75121` |
| CONCRETE | `CONCRETE/PROJECT/CONCRETE_CRACK_AI/checkpoints/concrete4/concrete4_best.pt` | 19.6 MB | `6C52B938CF69DC2B704249F9F4F1C294B6AD98D0560FF48445B175CE93E0FCA5` |
| SOLAR | `SOLAR/PROJECT/SOLAR_CRACK_AI/checkpoints/solar2/solar2_best.pt` | 18.3 MB | `B471A4DD9BDCC67194AEA9ED89B95922F4AC7D6E99FF3FC3030524DAEF1E9C64` |

Each app finds its model through `"yolo_checkpoint"` in `<APP>/app/config.json` (a path relative to the app
folder), so do not move these files. Training details: `RESOURCES.md`, section 4.

**Not in this repository** (too big, or not allowed to be shared): Python environments (`.venv`), the big AI models
(Depth Pro, Qwen3-VL-2B, e5-small-v2, re-ranker), Depth Pro code, all datasets, older / unused model checkpoints,
app data (reports, uploads, databases), backups, the RAG search index (rebuilt automatically) and some documents.
Sections 4–7 explain how to get them.

---

## 3. Laptop needs

* Windows 10 / 11, Python **3.14** (the setup installs it if missing), internet for the first setup.
* Works on **any** laptop. The app picks a mode by itself:
  * **Full** — NVIDIA GPU with 4 GB or more and 12 GB+ RAM: detection, severity, Depth Pro, Qwen texts, document search (about 1 minute per photo).
  * **Standard** — smaller NVIDIA GPU: everything except Depth Pro.
  * **Quick** — no NVIDIA GPU: detection, severity, document search and a report with simple texts (about 15 seconds per photo).
* Free disk space: about 10 GB per app (Python packages about 5 GB, AI models about 6 GB).

---

## 4. Setup (one time)

1. Download this repository (green **Code** button → **Download ZIP**, then unzip) to the laptop, for example to
   `D:\MULTI_INDUSTRY_CRACK_DETECTION`. Use a short path without special characters.
2. For **each** app you want to use, open its folder and double-click **`setup_new_laptop.bat`**:
   * `STEEL\setup_new_laptop.bat`
   * `CONCRETE\setup_new_laptop.bat`
   * `SOLAR\setup_new_laptop.bat`

   It installs Python 3.14 (if missing), makes the app's own `.venv`, installs the right PyTorch (GPU or
   processor-only) and all packages from `requirements_app.txt`, then checks the laptop. Wait for
   **SETUP FINISHED** (5–20 minutes per app). The top-level start page needs the STEEL or the CONCRETE setup.
3. Download Depth Pro (section 5.1) if you want the mm estimates (Full mode only). Qwen3-VL-2B and e5-small-v2
   download **by themselves** at the first analysis (internet needed once).
4. Double-click **`start_app.bat`** in the top folder. Your browser opens the start page at http://127.0.0.1:7850.
   Click STEEL, CONCRETE or SOLAR. Only one app runs at a time (they share the graphics card).
   Each app can also be started alone with `<APP>\start_app.bat`.

More help: `USER_GUIDE.md` (quick start), `USER_MANUAL.md` (full manual with screenshots), `STEEL/README_NEW_LAPTOP.md`.

---

## 5. Download the AI models (not included)

All paths below are **inside each app folder** (`STEEL\`, `CONCRETE\` or `SOLAR\`). Run the commands in PowerShell
**from that app folder**, after `setup_new_laptop.bat`. If you use more than one app, download once and copy the
files into the other app folders.

### 5.1 Apple Depth Pro (camera distance → mm estimates; Full mode only)

* Code: https://github.com/apple/ml-depth-pro (Apple sample-code licence)
* Weights `depth_pro.pt` (about 1.9 GB): the link is in that repository's `get_pretrained_models.sh`
  (https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt)
* Expected SHA-256: `3EB35CA68168AD3D14CB150F8947A4EDF85589941661FDB2686259C80685C0CE`

Where the files must go (example for STEEL — for CONCRETE / SOLAR use `CONCRETE_CRACK_AI` / `SOLAR_CRACK_AI`):

| What | Put it here |
|---|---|
| the unzipped `ml-depth-pro` repository (must contain `src\depth_pro\`) | `STEEL\PROJECT\STEEL_CRACK_AI\models\depth\ml-depth-pro\` |
| `depth_pro.pt` | `STEEL\models\depth_pro.pt` |

```powershell
# run from inside STEEL\ (change STEEL_CRACK_AI for CONCRETE / SOLAR)
New-Item -ItemType Directory -Force models, PROJECT\STEEL_CRACK_AI\models\depth | Out-Null
curl.exe -L -o ml-depth-pro.zip https://github.com/apple/ml-depth-pro/archive/refs/heads/main.zip
Expand-Archive ml-depth-pro.zip PROJECT\STEEL_CRACK_AI\models\depth
Rename-Item PROJECT\STEEL_CRACK_AI\models\depth\ml-depth-pro-main ml-depth-pro
Remove-Item ml-depth-pro.zip
curl.exe -L -o models\depth_pro.pt https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt
(Get-FileHash models\depth_pro.pt -Algorithm SHA256).Hash   # should be 3EB35CA6...C0CE
```

Without Depth Pro the app still works; it just gives no mm estimates.

### 5.2 Qwen3-VL-2B-Instruct (AI picture description and advice texts; NVIDIA GPU only)

* https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct (Apache-2.0, about 4.3 GB)
* **Automatic:** downloaded at the first Full / Standard analysis into `<APP>\models\hf_cache\`.
* **Optional (recommended on laptops with a small Windows page file):** make a copy in 500 MB pieces, which loads
  more reliably. It is saved in `<APP>\models\Qwen3-VL-2B-Instruct-sharded\` and used automatically when present:

  ```powershell
  .\.venv\Scripts\python.exe pipeline\make_qwen_shards.py
  ```

### 5.3 intfloat/e5-small-v2 (document search embeddings, CPU)

* https://huggingface.co/intfloat/e5-small-v2 (MIT, about 130 MB)
* **Automatic:** downloaded at the first analysis into `<APP>\models\hf_cache\`.
* To download it in advance:

  ```powershell
  $env:HF_HOME = "$PWD\models\hf_cache"
  .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/e5-small-v2')"
  ```

### 5.4 Re-ranker cross-encoder/ms-marco-MiniLM-L-6-v2 (optional; only for the RAG evaluation)

* https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2 (Apache-2.0, about 90 MB)
* The apps do **not** need it. Only `pipeline\rag_eval.py search` uses it; by default (for all three apps) it looks
  in `STEEL\models\reranker_ms-marco-MiniLM-L-6-v2\`, or in the folder you give with `--reranker`.

  ```powershell
  # run from inside STEEL\
  .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-MiniLM-L-6-v2', local_dir='models/reranker_ms-marco-MiniLM-L-6-v2')"
  ```

### 5.5 YOLO11 base weights (only for re-training)

`yolo11s-seg.pt` (STEEL / CONCRETE) and `yolo11s.pt` (SOLAR) from https://github.com/ultralytics/assets/releases
(AGPL-3.0). Ultralytics also downloads them by itself when a training script asks for them.

---

## 6. Datasets (not included — only needed to re-train or re-test)

The apps do **not** need any dataset. The training / evaluation scripts in `pipeline\` expect the data in
`<APP>\DATASET\` and `<APP>\models_data\` (preparation steps: each app's `CLAUDE.md` and `RESOURCES.md`).
Please respect each licence and cite the authors (full citations in `RESOURCES.md`).

**STEEL**

| Dataset | Link | Licence |
|---|---|---|
| Steelcrack (BGCrack paper) | https://github.com/hzlbbfrog/Civil-dataset | Apache-2.0 repository |
| CSB — Cracks in Steel Bridges (v3) | https://data.4tu.nl/datasets/6162a9b6-2a20-4600-8207-e9dcd53a264a | **CC BY-NC-ND 4.0** (non-commercial, no sharing of changed data) |
| BAM Semantic Segmentation for Hot Cracking | https://zenodo.org/records/16919145 | CC BY 4.0 |

**CONCRETE**

| Dataset | Link | Licence |
|---|---|---|
| CrackSeg9k (only the Rissbilder, Volker and noncrack parts used) | https://doi.org/10.7910/DVN/EGIEBY | CC0 1.0 |
| Özgenel Concrete Crack Segmentation | https://data.mendeley.com/datasets/jwsn7tfbrp/1 | CC BY 4.0 |
| DeepCrack | https://github.com/yhlleo/DeepCrack | **non-commercial research / education only** |
| SUT-Crack (v6, `1-Segmentation` part) | https://data.mendeley.com/datasets/gsbmknrhkv/6 | CC BY 4.0 |
| DamSegment (`Damage Segmentaion.zip`) | https://data.mendeley.com/datasets/z5z6gtt5t4/1 | CC BY 4.0 |
| RC1841 | https://data.mendeley.com/datasets/yfhwfcrfmk/1 | CC BY 4.0 |
| MDMCS (`HRCDS.zip`) | https://data.mendeley.com/datasets/6x4dzzrs2h/2 | CC BY 4.0 |

**SOLAR** (all from Roboflow Universe, CC BY 4.0, YOLO format)

| Dataset | Link |
|---|---|
| Solar Panel Dataset - 6rainstorm (v1) | https://universe.roboflow.com/6rianstorm/solar-panel-dataset-6rainstorm/dataset/1 |
| Detection for defects in solar panels (v10) | https://universe.roboflow.com/defects-kgig6/detection-for-defects-in-solar-panels |
| Solar Panel Fault Dataset (v1) | https://universe.roboflow.com/yolo-fisdp/solar-panel-fault-dataset-nzzte |
| Solar Panel Cracks (v1) | https://universe.roboflow.com/ali-rwfnz/solar-panel-cracks |
| Bird Drop Detection (v1) | https://universe.roboflow.com/research-smnje/bird-drop-detection-aiuff |
| Solar Panel Damage Detection (v4) | https://universe.roboflow.com/solar-panel-damage-classification-crto7/solar-panel-damage-detection-7o9c4 |

---

## 7. Documents for the advice search (RAG)

The app searches the files in `<APP>\rag_documents\`. The search index is **built automatically** the first time
(saved in `<APP>\results\rag\index\`). If you add or remove a document later, delete that `index` folder so it is
rebuilt. Do not put other files (such as notes) into `rag_documents\` — every `.pdf`, `.md` and `.txt` there is searched.

**Included** (may be shared): US government works (public domain), Wikipedia texts (CC BY-SA 4.0, © Wikipedia
contributors) and the team's own short notes.

| App | Included files | Wikipedia article links |
|---|---|---|
| STEEL | FHWA-NHI-16-016, FHWA-IF-13-020, NIST/NBS Monograph 156, NASA SP-8082, 3 own notes (ISO 17637 / ASTM E709 / ASTM E165 summaries — not the paid standards), 4 Wikipedia texts | https://en.wikipedia.org/wiki/Welding_defect, https://en.wikipedia.org/wiki/Fatigue_(material), https://en.wikipedia.org/wiki/Stress_corrosion_cracking, https://en.wikipedia.org/wiki/Hydrogen_embrittlement |
| CONCRETE | USACE EM 1110-2-2002, USBR Guide to Concrete Repair (2015), FHWA Bridge Inspector's Reference Manual Vol. 1, own project notes, 4 Wikipedia texts | https://en.wikipedia.org/wiki/Concrete_degradation, https://en.wikipedia.org/wiki/Alkali%E2%80%93silica_reaction, https://en.wikipedia.org/wiki/Concrete_cover, https://en.wikipedia.org/wiki/Spall |
| SOLAR | 6 Wikipedia texts | https://en.wikipedia.org/wiki/Solar_panel, https://en.wikipedia.org/wiki/Photovoltaic_module, https://en.wikipedia.org/wiki/Photovoltaic_system, https://en.wikipedia.org/wiki/Solar_cell, https://en.wikipedia.org/wiki/Soiling_(solar_energy), https://en.wikipedia.org/wiki/Potential-induced_degradation |

**Not included** (free to download, but re-sharing is not clearly allowed). For the same results as ours, download
them and save them **with exactly these file names**:

| App | Save as `<APP>\rag_documents\…` | Download link |
|---|---|---|
| STEEL | `IAEA_Non_Destructive_Testing.pdf` | https://www-pub.iaea.org/MTCD/Publications/PDF/TCS-26_web.pdf |
| STEEL | `HSE_Best_Practice_NDT.pdf` | https://www.hse.gov.uk/comah/assets/docs/ndt2.pdf |
| STEEL | `BIS_NDT_Metals_Brochure.pdf` | https://www.bis.gov.in/wp-content/uploads/2024/11/Brochure-Non-Destructive-Testing-of-Metals.pdf |
| CONCRETE | `FEMA_306_Evaluation_of_Earthquake_Damaged_Concrete_and_Masonry_Wall_Buildings.pdf` | https://nehrpsearch.nist.gov/static/files/NIST/PB2001100763.pdf |
| SOLAR | `IEA_PVPS_T13-01_2014_Review_of_Failures_of_PV_Modules.pdf` | https://iea-pvps.org/wp-content/uploads/2020/01/IEA-PVPS_T13-01_2014_Review_of_Failures_of_Photovoltaic_Modules_Final.pdf |
| SOLAR | `IEA_PVPS_T13-10_2018_Review_IR_EL_Imaging_PV_Field.pdf` | https://iea-pvps.org/wp-content/uploads/2020/01/Review_on_IR_and_EL_Imaging_for_PV_Field_Applications_by_Task_13.pdf |
| SOLAR | `IEA_PVPS_T13-21_2022_Soiling_Losses_PV_Plants.pdf` | https://iea-pvps.org/wp-content/uploads/2023/01/IEA-PVPS-T13-21-2022-REPORT-Soiling-Losses-PV-Plants.pdf |

The SOLAR app has **only Wikipedia texts** until you add the three IEA PVPS reports, so its advice is much better
with them.

---

## 8. Test scores (Test pictures never used for training; 1.0 = perfect)

**STEEL — experiment7** (pixel IoU): Steelcrack 0.777 · Zenodo weld micro-sections 0.774 · CSB bridge pieces 0.544 ·
CSB full-size bridge photos 0.197 (with the quick fix).

**CONCRETE — concrete4** (pixel IoU): CrackSeg9k walls 0.420 · Özgenel pieces 0.760 · Özgenel full photos 0.687 ·
DeepCrack 0.680 · SUT-Crack 0.525 · DamSegment 0.493 · MDMCS 0.802 (12 pictures) · RC1841 0.603.

**SOLAR — solar2** (box mAP50, IoU 0.5): decision set of 553 pictures **0.528** (solar1: 0.313) · old test, clean
part 0.512 · all new test sets 0.547. Per class: Physical Damage 0.656, Non Defective 0.589, Snow 0.546,
Defective 0.506, Dusty 0.462, Bird Drop 0.410.

Tables: `STEEL/results/compare_exp7/`, `CONCRETE/results/compare_concrete4/`, `SOLAR/results/compare_solar3/`,
`SOLAR/results/solar2_compare/`.

---

## 9. Known limitations (please read)

1. **Very wide gaps between slabs** are not detected well (concrete).
2. **Photos taken at an angle with grass, soil or slab edges** can give false marks. Take photos from straight above,
   close to the crack, in good light.
3. **Big full-size steel bridge photos are still hard** (IoU about 0.2). Take closer photos.
4. **Depth Pro gives the camera-to-surface distance, NOT the crack depth.** mm sizes are rough (±30 %). Real crack
   depth needs a physical test (for example ultrasonic testing).
5. **SOLAR:** boxes, not exact shapes; broken / delaminated glass is often called "Dusty" and impact holes "Bird
   Drop"; hidden faults (micro-cracks, hot spots) need EL / thermal cameras; no power-loss value from a photo.
6. The AI texts are **screening help only** — not a certified inspection, no pass/fail decision.
7. **Study / non-commercial use only** (CSB and DeepCrack data; Ultralytics YOLO is AGPL-3.0).

---

## 10. Documents in this repository

| File | What it is |
|---|---|
| `USER_GUIDE.md` | quick start (1–2 pages) |
| `USER_MANUAL.md` | full manual with screenshots |
| `PROJECT_SUMMARY.md` | short project summary for the college report |
| `WORK_RECORD.md` | everything done in the project, by date |
| `RESOURCES.md` | every dataset, model, software, document and licence, with checksums and citations |
| `<APP>/CLAUDE.md` | detailed work notes per app |
| `STEEL/docs/PROJECT_GUIDE.*` | technical guide of the first (steel) version |

Note: these documents describe the project as it was on the team's laptop (`D:\MULTI_INDUSTRY_CRACK_DETECTION`,
with backups and datasets). Folders they mention such as `BACKUPS\`, `models_data\` or `app_data\` are **not** in
this repository.

## 11. Credits and licence

Datasets: Steelcrack (He et al. 2024), CSB (Kompanets et al. 2024), BAM hot cracking (Liepold et al. 2025),
CrackSeg9k (Kulkarni et al. 2022), Özgenel (2019), DeepCrack (Liu et al. 2019), SUT-Crack (Sabouri & Sepidbar 2023),
DamSegment (Gharehbaghi et al. 2025), RC1841 (Wang et al. 2025), MDMCS (Guo & Bao 2025), and the Roboflow Universe
solar datasets listed above. Models: Ultralytics YOLO11, Apple Depth Pro, Qwen3-VL-2B, e5-small-v2. Full citations:
`RESOURCES.md`. Licence and use conditions: [`LICENSE.md`](LICENSE.md).
