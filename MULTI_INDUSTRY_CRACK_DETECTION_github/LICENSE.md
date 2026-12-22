# Licence and use note

**Multi-Industry Crack Detection (STEEL + CONCRETE + SOLAR)**
Student project, Department of Computer Science and Engineering, M. S. Ramaiah University of Applied Sciences
(MSRUAS), Bengaluru.

## 1. Study / non-commercial use only

This project, its code, its trained models and its results are shared **for study, teaching and non-commercial
research only**. Do **not** use them in a commercial product or a paid service.

The reasons are the licences of the data and tools it is built on:

| Item | Licence | What it means here |
|---|---|---|
| **CSB — Cracks in Steel Bridges** (steel training data) | CC BY-NC-ND 4.0 | non-commercial only; changed versions of the data must not be shared (so no CSB pictures or pieces are in this repository) |
| **DeepCrack** (concrete training data) | non-commercial research and education only | non-commercial only (no DeepCrack pictures are in this repository) |
| **Ultralytics YOLO11** (detection / segmentation framework, base weights) | **AGPL-3.0** | free for open and research use; if you share a changed program, you must share its source code under AGPL-3.0; commercial use needs an Ultralytics licence |
| PyMuPDF (if installed) | AGPL-3.0 | same AGPL note as Ultralytics |

The three trained models in this repository (`experiment7_best.pt`, `concrete4_best.pt`, `solar2_best.pt`) were
trained with Ultralytics YOLO11 and partly on CSB / DeepCrack data, so they follow the **same non-commercial and
AGPL-3.0 conditions**.

## 2. Other licences (keep their notices)

* **Apple Depth Pro** — Apple sample-code licence (not included here; download it yourself, keep Apple's notice).
* **Qwen3-VL-2B-Instruct** — Apache-2.0. **intfloat/e5-small-v2** — MIT. **cross-encoder/ms-marco-MiniLM-L-6-v2** — Apache-2.0.
* FAISS — MIT. Gradio — Apache-2.0. PyTorch — BSD-3. OpenCV — Apache-2.0.
* Datasets: Steelcrack (Apache-2.0 repository), BAM hot cracking, Özgenel, SUT-Crack, DamSegment, RC1841, MDMCS and the
  Roboflow solar datasets (CC BY 4.0), CrackSeg9k (CC0 1.0). Full list with citations: `RESOURCES.md`.

## 3. Documents in `*/rag_documents/`

Only documents that may be shared are included:

* US government works (FHWA, NASA, NIST/NBS, USACE, USBR) — public domain in the USA.
* Wikipedia article texts (`Wikipedia_*.txt`) — **CC BY-SA 4.0**, © Wikipedia contributors. Each file is the text of
  the English Wikipedia article of (nearly) the same name, for example `Wikipedia_Spall.txt` →
  https://en.wikipedia.org/wiki/Spall (full list of article links in `README.md`, section 7). These texts are shared
  under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
* Short project notes written by the team (`ISO_17637_…md`, `ASTM_E709_…md`, `ASTM_E165_…md`,
  `Project_summary_notes_concrete.md`) — these are our own summaries, **not** the paid ISO / ASTM standards.

The IAEA, HSE, BIS, FEMA and IEA PVPS documents are free to download but are **not** included here, because their
terms do not clearly allow re-sharing. Download links are in `README.md`.

## 4. No warranty and no certified inspection

The software is provided "as is", without any warranty. Its results are **screening help only**: they are not a
certified inspection and give no pass/fail or safety decision. Every report must be checked and approved by a
qualified person.
