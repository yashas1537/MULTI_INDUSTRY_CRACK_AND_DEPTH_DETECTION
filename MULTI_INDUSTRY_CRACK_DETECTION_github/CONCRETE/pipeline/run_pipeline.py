r"""CONCRETE_CRACK_AI full pipeline:  image -> YOLO11 -> Depth Pro -> Qwen3-VL -> RAG -> one HTML report.

Run (one or more images):
    .\.venv\Scripts\python.exe pipeline\run_pipeline.py results\app_tests\crack_rissbilder.png
Reports are written to results\reports\<image name>_report.html (+ .json).

Models are loaded ONE AT A TIME and GPU memory is freed between them (fits a 4 GB GPU):
  1. YOLO11s-seg concrete model (app\config.json) -> crack mask + crack numbers
  2. Apple Depth Pro (models\depth_pro.pt, fp16)   -> distance map
  3. RAG search (e5-small-v2 on CPU + FAISS)     -> relevant document passages
  4. Qwen3-VL-2B (4-bit)                         -> crack description + RAG answer
"""
import argparse
import base64
import gc
import html
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEPTH_NOTE, ROOT, crack_depth_stats, depth_colour_image, free_gpu,  # noqa: E402
                    overlay_image, run_depth_pro, run_yolo)

OUT = ROOT / "results/reports"


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ----------------------------------------------------------------------------- stages
def stage_yolo(items):
    for it in items:
        mask, info = run_yolo(it["path"])
        it["mask"], it["yolo"] = mask, info
        it["overlay"] = overlay_image(cv2.imread(str(it["path"])), mask)
        cv2.imwrite(str(it["work"] / "overlay.png"), it["overlay"])
        log(f"YOLO   {it['path'].name}: {info['crack_count']} cracks, {info['crack_area_percent']}% of image")


def stage_depth(items):
    for it in items:
        try:
            depth, dinfo = run_depth_pro(it["path"])
            it["depth_run"] = dinfo
            it["depth_stats"] = crack_depth_stats(depth, it["mask"])
            it["depth_img"] = depth_colour_image(depth, it["mask"])
            np.save(it["work"] / "depth_metres.npy", depth.astype(np.float32))
            log(f"DEPTH  {it['path'].name}: {dinfo['device']}, peak GPU {dinfo['gpu_peak_gb']} GB")
        except Exception as e:  # keep going - the report will say depth failed
            it["depth_run"], it["depth_stats"], it["depth_img"] = {"error": str(e)}, {}, None
            log(f"DEPTH  {it['path'].name}: FAILED ({e})")
        free_gpu()


def rag_question(yolo):
    if yolo["crack_count"] == 0:
        return "How should a concrete surface be visually inspected for cracks, and what follow-up testing is used?"
    orient = sorted({c["orientation"] for c in yolo["cracks"]})
    return (f"How should a crack in concrete be inspected and repaired? "
            f"({yolo['crack_count']} {'/'.join(orient)} surface crack(s) found on the photo)")


def stage_rag_search(items):
    from rag_module import Retriever
    r = Retriever()
    for it in items:
        it["rag_question"] = rag_question(it["yolo"])
        it["rag_hits"] = r.search(it["rag_question"], k=6, group="inspection_repair")
        log(f"RAG    {it['path'].name}: {len(it['rag_hits'])} passages retrieved")
    del r
    gc.collect()


def stage_qwen(items):
    from rag_module import answer_question
    from vlm_module import MODEL_ID, QwenVL, describe_cracks
    vlm = QwenVL()
    log(f"QWEN   loaded {MODEL_ID} (4-bit) in {vlm.load_seconds}s")
    for it in items:
        if it["yolo"]["crack_count"] > 0:
            it["vlm_prompt"], it["vlm_text"], s = describe_cracks(vlm, it["path"], it["work"] / "overlay.png", it["yolo"])
        else:
            it["vlm_prompt"], it["vlm_text"], s = "", "No cracks were detected by YOLO, so no crack description was made.", 0
        # The RAG answer is general guidance from the documents. The photo context is only the short
        # crack summary inside the question (passing the whole numbered description confused the small model).
        it["rag_prompt"], ans = answer_question(vlm, it["rag_question"], it["rag_hits"])
        it["rag_answer"] = clean_rag_answer(ans)
        log(f"QWEN   {it['path'].name}: description {s}s + RAG answer done")
    it_peak = vlm.peak_gb()
    vlm.close()
    for it in items:
        it["qwen_peak_gb"] = it_peak


# ----------------------------------------------------------------------------- report
def b64(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


from text_utils import md_to_html  # noqa: E402,F401  (moved to a small torch-free module; still available here)


def severity_of(text):
    """Find the first Low/Medium/High word on the 'Severity' line of the Qwen description."""
    for line in text.splitlines():
        if "severity" in line.lower():
            m = re.search(r"\b(low|medium|moderate|high)\b", line, re.I)
            if m:
                return {"moderate": "Medium"}.get(m.group(1).lower(), m.group(1).capitalize())
    return "Not stated"


def clean_rag_answer(ans):
    """Keep the answer from the 'Inspection' heading onwards (drop any unlabeled list before it)."""
    m = re.search(r"^\W*inspection\W*$", ans, re.I | re.M)
    return ans[m.start():].strip() if m and m.start() > 0 else ans


CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1d2430}
.wrap{max-width:1150px;margin:0 auto;padding:24px}
header{background:#1f3a5f;color:#fff;padding:20px 24px}
header h1{margin:0;font-size:24px} header p{margin:4px 0 0;opacity:.85}
section{background:#fff;border-radius:8px;padding:18px 22px;margin:16px 0;box-shadow:0 1px 3px rgba(0,0,0,.08)}
h2{margin-top:0;font-size:19px;color:#1f3a5f;border-bottom:2px solid #e3e8ef;padding-bottom:6px}
.imgs{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.imgs figure{margin:0} .imgs img{width:100%;border:1px solid #d5dbe3;border-radius:4px}
figcaption{font-size:13px;color:#555;text-align:center;margin-top:4px}
table{border-collapse:collapse;width:100%;font-size:14px} th,td{border:1px solid #dde3ea;padding:6px 8px;text-align:left}
th{background:#eef2f7}
.kpis{display:flex;gap:12px;flex-wrap:wrap}
.kpi{flex:1;min-width:150px;background:#eef2f7;border-radius:6px;padding:10px 14px}
.kpi b{display:block;font-size:22px} .kpi span{font-size:13px;color:#555}
.sev-Low{background:#e3f4e7}.sev-Medium{background:#fff3d6}.sev-High{background:#fde2e1}
.warn{background:#fff8e1;border-left:5px solid #f0a500;padding:10px 14px;border-radius:4px}
.cite{text-decoration:none;font-weight:600;color:#1f5fa8}
.small{font-size:12px;color:#666}
"""


def write_report(it):
    y, ds = it["yolo"], it.get("depth_stats") or {}
    sev = severity_of(it["vlm_text"]) if y["crack_count"] else "None"
    stem = it["path"].stem
    orig = cv2.imread(str(it["path"]))
    imgs = [(orig, "Original image"), (it["overlay"], "YOLO crack overlay (red)")]
    if it.get("depth_img") is not None:
        imgs.append((it["depth_img"], "Depth Pro distance map (orange line = crack)"))
    figs = "".join(f'<figure><img src="{b64(i)}"><figcaption>{c}</figcaption></figure>' for i, c in imgs)

    crack_rows = "".join(
        f"<tr><td>{n}</td><td>{c['location']}</td><td>{c['orientation']}</td><td>{c['approx_length_px']}</td>"
        f"<td>{c['approx_mean_width_px']}</td><td>{c['area_px']}</td><td>{c['confidence']}</td></tr>"
        for n, c in enumerate(y["cracks"], 1)) or '<tr><td colspan="7">No cracks detected</td></tr>'

    if ds.get("crack_region"):
        dr = lambda k: ds[k]  # noqa: E731
        depth_html = f"""<table><tr><th>Region</th><th>Min (m)</th><th>Mean (m)</th><th>Median (m)</th><th>Max (m)</th></tr>
        <tr><td>Inside crack ({ds['crack_pixels']} px)</td><td>{dr('crack_region')['min_m']}</td><td>{dr('crack_region')['mean_m']}</td><td>{dr('crack_region')['median_m']}</td><td>{dr('crack_region')['max_m']}</td></tr>
        <tr><td>Surrounding surface ({ds['surrounding_pixels']} px)</td><td>{dr('surrounding_surface')['min_m']}</td><td>{dr('surrounding_surface')['mean_m']}</td><td>{dr('surrounding_surface')['median_m']}</td><td>{dr('surrounding_surface')['max_m']}</td></tr>
        <tr><td>Whole image</td><td>{dr('whole_image')['min_m']}</td><td>{dr('whole_image')['mean_m']}</td><td>{dr('whole_image')['median_m']}</td><td>{dr('whole_image')['max_m']}</td></tr></table>
        <p>Median difference (crack − surroundings): <b>{ds['median_difference_crack_minus_surface_mm']} mm</b>,
        robust z-score {ds['robust_z_score']} → {html.escape(ds['interpretation'])}.</p>"""
    elif it.get("depth_run", {}).get("error"):
        depth_html = f"<p>Depth Pro failed: {html.escape(it['depth_run']['error'])}</p>"
    else:
        depth_html = "<p>No crack detected, so no crack-area depth statistics.</p>"

    src_rows = "".join(
        f'<tr id="src{n}"><td>[{n}]</td><td><a href="{h["url"]}">{html.escape(h["title"])}</a><br>'
        f'<span class="small">{h["source"]} — {html.escape(h["publisher"])}</span></td><td>{h["page"]}</td>'
        f'<td>{h["score"]}</td></tr>' for n, h in enumerate(it["rag_hits"], 1))

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Concrete crack report - {stem}</title><style>{CSS}</style></head><body>
<header><h1>Concrete Crack Inspection Report — {html.escape(it['path'].name)}</h1>
<p>Generated {datetime.now():%d %b %Y %H:%M} by CONCRETE_CRACK_AI pipeline (local, free models). AI-assisted screening — not a certified inspection.</p></header>
<div class="wrap">
<section><h2>Summary</h2><div class="kpis">
<div class="kpi"><b>{y['crack_count']}</b><span>cracks detected (YOLO, conf ≥ {y['confidence_threshold']})</span></div>
<div class="kpi"><b>{y['crack_pixels']:,} px</b><span>crack area</span></div>
<div class="kpi"><b>{y['crack_area_percent']}%</b><span>of image area</span></div>
<div class="kpi sev-{sev}"><b>{sev}</b><span>indicative visual severity (Qwen3-VL opinion)</span></div>
</div></section>
<section><h2>Images</h2><div class="imgs">{figs}</div></section>
<section><h2>Crack statistics (YOLO11 segmentation)</h2>
<p class="small">Image size {y['width']}×{y['height']} px. Sizes are in pixels; real size in mm is unknown without a scale.</p>
<table><tr><th>#</th><th>Location</th><th>Orientation</th><th>Approx. length (px)</th><th>Approx. mean width (px)</th><th>Area (px)</th><th>Confidence</th></tr>{crack_rows}</table></section>
<section><h2>Depth Pro — camera-to-surface distance</h2>
<div class="warn"><b>Important limitation:</b> {html.escape(DEPTH_NOTE)} Absolute distances are approximate because the camera's focal length is unknown.</div>
{depth_html}</section>
<section><h2>Crack description (Qwen3-VL-2B vision-language model)</h2>{md_to_html(it['vlm_text'])}
<p class="small">AI-generated visual observation, not independently verified.</p></section>
<section><h2>Inspection &amp; repair guidance (RAG)</h2>
<p class="small">Question asked: {html.escape(it['rag_question'])}</p>{md_to_html(it['rag_answer'])}
<h4>Sources used</h4><table><tr><th>#</th><th>Document</th><th>Page</th><th>Similarity</th></tr>{src_rows}</table></section>
<section><h2>About this report</h2><p class="small">
Models: YOLO11s-seg concrete crack model (set in app\\config.json); Apple Depth Pro (depth_pro.pt, fp16);
Qwen/Qwen3-VL-2B-Instruct (4-bit NF4); embeddings intfloat/e5-small-v2 + FAISS.
Depth Pro run: {html.escape(json.dumps(it.get('depth_run', {})))}. Qwen peak GPU: {it.get('qwen_peak_gb')} GB.<br>
This is an AI-assisted screening summary. It does not replace non-destructive testing or a qualified inspector,
and it does not give pass/fail decisions.</p></section>
</div></body></html>"""
    html_path = OUT / f"{stem}_report.html"
    html_path.write_text(page, encoding="utf-8")
    data = {k: v for k, v in it.items() if k not in ("mask", "overlay", "depth_img", "work")}
    data["path"] = str(it["path"])
    data["severity"] = sev
    data["depth_limitation"] = DEPTH_NOTE
    (OUT / f"{stem}_report.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    return html_path


def main():
    ap = argparse.ArgumentParser(description="Concrete crack analysis pipeline -> HTML report")
    ap.add_argument("images", nargs="+", help="one or more image paths")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for p in args.images:
        p = Path(p).resolve()
        if not p.exists():
            sys.exit(f"Image not found: {p}")
        work = OUT / "work" / p.stem
        work.mkdir(parents=True, exist_ok=True)
        items.append({"path": p, "work": work})

    t0 = time.time()
    log("Stage 1/4: YOLO11 segmentation");           stage_yolo(items);       free_gpu()
    log("Stage 2/4: Depth Pro");                      stage_depth(items);      free_gpu()
    log("Stage 3/4: RAG document search (CPU)");     stage_rag_search(items)
    log("Stage 4/4: Qwen3-VL description + RAG answer"); stage_qwen(items);   free_gpu()
    for it in items:
        log(f"REPORT {write_report(it)}")
    log(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
