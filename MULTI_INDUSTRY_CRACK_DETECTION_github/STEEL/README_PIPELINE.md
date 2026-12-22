# STEEL_CRACK_AI – how to run the full pipeline

## One command

Open PowerShell in VS Code (in the `STEEL_CRACK_AI` folder) and paste:

```powershell
.\.venv\Scripts\python.exe pipeline\run_pipeline.py "C:\path\to\your\image.png"
```

To process several images at once (faster – each model loads only once):

```powershell
.\.venv\Scripts\python.exe pipeline\run_pipeline.py DATASET\Test\images\000001.png DATASET\Test\images\000265.png
```

The report appears in `results\reports\<image name>_report.html`. Double-click it to open it in your browser.
A machine-readable copy is saved next to it as `<image name>_report.json`.
Time: about 1.5 minutes for one image, about 4.5 minutes for three.

## What happens (models load one at a time, so it fits a 4 GB GPU)

| Step | Model | What it gives |
|---|---|---|
| 1 | YOLO11n-seg (`PROJECT\...\protected_baseline\experiment1_best_protected.pt`, read-only) | crack mask, number of cracks, area, per-crack location/orientation/length/width (pixels) |
| 2 | Apple Depth Pro (`BACKUPS\depth_pro.pt`, read in place, half precision) | camera-to-surface distance map; depth inside crack vs surroundings |
| 3 | RAG search: `intfloat/e5-small-v2` + FAISS on CPU (`results\rag\index`) | 6 most relevant passages from `rag_documents\` |
| 4 | `Qwen/Qwen3-VL-2B-Instruct` in 4-bit | crack description + inspection/repair guidance with source numbers |

The report contains: original image, crack overlay, depth map, crack statistics, depth statistics,
Qwen description, RAG guidance with sources, and the depth limitation note.

## Important limitation

Depth Pro estimates the **distance from the camera to the visible surface**. It does **not** measure how deep
a crack goes into the steel. Real crack depth needs calibration or a suitable test (for example ultrasonic testing).
All results are AI-assisted screening, not a certified inspection.

## Other scripts in `pipeline\`

| Script | Purpose |
|---|---|
| `part1_yolo_eval.py` | YOLO evaluation on the Test split → `results\yolo_eval` |
| `part2_depth.py [image]` | Depth Pro on one image → `results\depth` |
| `part3_vlm.py [image]` | Qwen3-VL description → `results\vlm` |
| `part4_rag.py ["question"]` | (Re)build RAG index from `rag_documents\` and answer a question → `results\rag` |
| `step0_backup_inventory.py` | List what is inside the BACKUPS zips → `results\backup_inventory.md` |
| `make_qwen_shards.py` | One-time: split the Qwen model into small files (fixes "paging file is too small") |
| `common.py`, `vlm_module.py`, `rag_module.py` | Shared code |

## Setup notes for this laptop

- Model downloads are stored in the project folder: `STEEL\models\` (`hf_cache`, `Qwen3-VL-2B-Instruct-sharded`,
  `depth_pro.pt`).
  On another computer set the folder with: `$env:STEEL_CRACK_MODEL_CACHE = "X:\some\folder\hf_cache"`.
  The first run downloads Qwen3-VL-2B (~4.3 GB) and e5-small-v2 (~130 MB), then run
  `.\.venv\Scripts\python.exe pipeline\make_qwen_shards.py` once.
- Extra packages installed into `.venv`: timm, pillow-heif, transformers, accelerate, bitsandbytes,
  sentence-transformers, faiss-cpu, pypdf.
- To add your own documents to the RAG: put PDF / TXT / MD files in `rag_documents\`, then run
  `.\.venv\Scripts\python.exe pipeline\part4_rag.py`.
