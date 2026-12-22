"""Build the SOLAR HTML report (and PDF via Microsoft Edge headless) from a stored record + human review."""
import base64
import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent / "pipeline"))
sys.path.insert(0, str(APP))

from text_utils import md_to_html  # noqa: E402
import solar_depth  # noqa: E402
from solar_detect import CLASS_HEX, CLASS_MEANING  # noqa: E402
from storage import (DATA, STATUS_PENDING, STATUS_REINSPECT, STATUS_REJECTED, STATUS_VERIFIED,  # noqa: E402
                     get_report, get_reviews, report_folder)

SEV_COLOURS = {"None": "#9c9c9c", "Low": "#0aac23", "Medium": "#fbb315", "High": "#f18a59", "Critical": "#dc3c3d"}
STATUS_STYLE = {
    STATUS_PENDING: ("#fff6dd", "#f2a600", "⏳"),
    STATUS_VERIFIED: ("#e3f5e6", "#0aac23", "✔"),
    STATUS_REJECTED: ("#fde4e4", "#dc3c3d", "✖"),
    STATUS_REINSPECT: ("#fdebe1", "#f18a59", "↻"),
}

CSS = """
*{box-sizing:border-box} body{font-family:'Segoe UI',Arial,sans-serif;margin:0;background:#f9f9f9;color:#191919;font-size:14px}
.wrap{max-width:1100px;margin:0 auto;padding:18px}
header{background:#1f3a5f;color:#fff;padding:18px 22px}
header h1{margin:0;font-size:22px} header .meta{margin-top:4px;font-size:13px;opacity:.9}
.status{margin:14px 0;padding:12px 16px;border-left:6px solid;border-radius:6px;font-size:16px;font-weight:600}
.status small{display:block;font-weight:400;font-size:13px;margin-top:3px}
section{background:#fff;border:1px solid #e6e8eb;border-radius:8px;padding:16px 20px;margin:14px 0}
h2{font-size:17px;margin:0 0 10px;color:#1f3a5f;border-bottom:2px solid #e8edf3;padding-bottom:6px}
h3{font-size:15px;margin:14px 0 6px;color:#1f3a5f} h4{margin:10px 0 4px;font-size:14px}
.tiles{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.tile{background:#f4f6f9;border-radius:6px;padding:10px 12px}
.tile b{display:block;font-size:19px} .tile span{font-size:12px;color:#666}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-weight:600;font-size:13px;color:#191919;background:#fff;border:2px solid #c8ced6}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:middle}
.imgs{display:grid;grid-template-columns:repeat(3,1fr);gap:10px} .imgs figure{margin:0;page-break-inside:avoid}
.imgs img{width:100%;border:1px solid #d5dbe3;border-radius:4px} figcaption{font-size:12px;color:#666;text-align:center}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0} th,td{border:1px solid #e1e5ea;padding:5px 7px;text-align:left;vertical-align:top}
th{background:#f1f4f8} tr{page-break-inside:avoid}
.warn{background:#fff8e1;border-left:5px solid #f2a600;padding:9px 13px;border-radius:4px;margin:8px 0}
.label{display:inline-block;background:#eef2ff;color:#253a8a;font-size:12px;padding:2px 8px;border-radius:4px;margin-bottom:6px}
.human{background:#f1f8f2;border-left:5px solid #0aac23;padding:8px 12px;border-radius:4px}
.small{font-size:12px;color:#666} .cite{color:#1f5fa8;text-decoration:none;font-weight:600}
details{margin-top:8px} summary{cursor:pointer;color:#1f5fa8}
.item{border-top:1px dashed #d5dbe3;padding-top:10px;margin-top:10px}
@media print{body{background:#fff} section{border:none;padding:6px 0} header{-webkit-print-color-adjust:exact;print-color-adjust:exact}
 .status,.badge,.dot,.sw,.tile,th,.warn,.human,.label{-webkit-print-color-adjust:exact;print-color-adjust:exact} details{display:block} details>*{display:block}}
"""


def _img(folder, name):
    p = Path(folder) / (name or "")
    if not name or not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def badge(level):
    c = SEV_COLOURS.get(level, "#c8ced6")
    return (f'<span class="badge" style="border-color:{c}"><span class="dot" style="background:{c}"></span>'
            f'{html.escape(str(level))}</span>')


def cls(name):
    return f'<span class="sw" style="background:{CLASS_HEX.get(name, "#999")}"></span>{html.escape(name)}'


def _sources(hits, prefix):
    rows = "".join(f'<tr id="{prefix}{n}"><td>[{n}]</td><td><a href="{h["url"]}">{html.escape(h["title"])}</a>'
                   f'<br><span class="small">{html.escape(h["source"])} — {html.escape(h["publisher"])}</span></td>'
                   f'<td>{h["page"]}</td><td>{h["score"]}</td></tr>' for n, h in enumerate(hits, 1))
    return f"<table><tr><th>#</th><th>Document</th><th>Page</th><th>Match</th></tr>{rows}</table>"


def _md(text, prefix):
    return md_to_html(text or "").replace('href="#src', f'href="#{prefix}')


def _corrections(corr):
    if not corr:
        return ""
    rows = "".join(f"<tr><td>{html.escape(c['rule'])}</td><td>{html.escape(c['original'])}</td>"
                   f"<td>{html.escape(c['why'])}</td></tr>" for c in corr)
    return (f"<details><summary>Fact-check: {len(corr)} sentence(s) corrected</summary>"
            f"<table><tr><th>Rule</th><th>Original AI sentence</th><th>Why it was changed</th></tr>{rows}</table></details>")


def depth_html(dp):
    if not dp:
        return ""
    if dp.get("none_png"):
        return f'<p class="small"><b>{html.escape(solar_depth.NO_DEFECT)}.</b></p>'
    rows = "".join(f"<tr><td>#{b['n']}</td><td>{cls(b['class'])}</td><td>{b['median_distance_m']}</td>"
                   f"<td>{b['range_m'][0]} – {b['range_m'][1]}</td><td>≈ {b['approx_box_cm'][0]} × {b['approx_box_cm'][1]}</td>"
                   f"<td>{html.escape(b['depth_useful'])}</td></tr>" for b in dp.get("boxes", []))
    return f"""<h4>Depth Pro — camera distance inside the boxes, and panel tilt</h4>
<table><tr><th>#</th><th>Type</th><th>Median distance (m)</th><th>5–95 % range (m)</th><th>Box size (cm, rough ±30 %)</th>
<th>Is depth useful for this type?</th></tr>{rows}</table>
<p><b>Panel tilt:</b> {html.escape(solar_depth.tilt_text(dp.get('tilt')))}.
<span class="small">The tilt is the angle between the panel surface and a surface facing the camera straight on. It is NOT
the tilt to the ground (the camera angle is unknown).</span></p>
<div class="warn"><b>Warning:</b> {html.escape(solar_depth.WARNING)}</div>"""


def build_html(rep, reviews):
    ai, hu = rep["ai"], rep["human"]
    folder = rep["folder"]
    status = rep["status"]
    bg, bd, icon = STATUS_STYLE.get(status, ("#eee", "#999", ""))
    if status == STATUS_VERIFIED:
        sub = f"Verified by {html.escape(rep['reviewer'])} ({html.escape(rep['reviewer_role'] or '')}) on {rep['reviewed_at']}"
    elif status == STATUS_PENDING:
        sub = "AI-generated results. Not yet checked by a person — do not use for decisions."
    else:
        sub = f"Decision by {html.escape(rep['reviewer'] or '')} ({html.escape(rep['reviewer_role'] or '')}) on {rep['reviewed_at']}"
    ov = ai["overall"]
    final = (hu or {}).get("final_severity") or "Not set yet"
    classes = ", ".join(f"{c} × {k}" for c, k in (ov.get("classes") or {}).items()) or "none"

    tiles = f"""<div class="tiles">
<div class="tile"><b>{ai['media_type'].capitalize()}</b><span>{html.escape(ai['file_name'])}</span></div>
<div class="tile"><b>{ov['defect_count']}</b><span>defects detected{(' (' + ov['count_note'] + ')') if ov.get('count_note') else ''}<br>{html.escape(classes)}</span></div>
<div class="tile"><b>{badge(ov['rule_severity'])}</b><span>rule-based severity (from the boxes)</span></div>
<div class="tile"><b>{badge(ov['ai_severity'])}</b><span>AI visual opinion (Qwen3-VL)</span></div>
<div class="tile"><b>{badge(final) if final in SEV_COLOURS else html.escape(final)}</b><span>FINAL severity (set by human reviewer)</span></div>
</div>"""
    note = ""
    if ov.get("no_defect"):
        note = ('<div class="warn"><b>No defect was detected.</b> The detector found no defect at confidence ≥ '
                f'{ai["settings"]["yolo_confidence"]}. Depth and AI text steps were skipped. A person should still '
                'look at the picture — small defects, cell cracks and hot spots can be missed (cell cracks need EL '
                'imaging, hot spots a thermal camera).</div>')
    plan = ai.get("run_plan") or {}
    if plan.get("name") and plan["name"] != "Full":
        note += f'<div class="warn"><b>{html.escape(plan["name"])} mode.</b> {html.escape(plan.get("summary", ""))}</div>'

    video = ""
    if ai["media_type"] == "video":
        v, m = ai["video"], ai["video"]["meta"]
        rows = "".join(f"<tr><td>{f['time_s']}</td><td>{f['defect_count']}</td>"
                       f"<td>{html.escape(', '.join(f'{c} × {k}' for c, k in f['classes'].items()))}</td>"
                       f"<td>{badge(f['level'])}</td></tr>" for f in v["frames"])
        tl = _img(folder, v.get("timeline_png", ""))
        video = f"""<section><h2>Video analysis</h2>
<p>Length {m['duration_s']} s, {m['width']}×{m['height']} px, {m['fps']} fps. Sampled {len(v['frames'])} frames
({v['sampled_fps']} per second); {v['frames_with_cracks']} frame(s) had defects. The most severe frames
(up to 3, at least 2 s apart) were used for depth and AI steps. Overlay video: <code>{v['overlay_video']}</code>.</p>
{f'<img src="{tl}" style="width:100%">' if tl else ''}
<details><summary>Table of all sampled frames ({len(v['frames'])})</summary>
<table><tr><th>Time (s)</th><th>Defects</th><th>Types</th><th>Rule severity</th></tr>{rows}</table></details></section>"""

    items_html = ""
    for it in ai["items"]:
        dp = it.get("depth") or {}
        figs = [(it["original"], "Original"), (it["overlay"], "Detected defects (coloured boxes, # = number in the table)")]
        if dp.get("png"):
            figs.append((dp["png"], "Depth Pro distance inside the boxes only"))
        elif dp.get("none_png"):
            figs.append((dp["none_png"], solar_depth.NO_DEFECT))
        fig_html = "".join(f'<figure><img src="{_img(folder, f)}"><figcaption>{c}</figcaption></figure>'
                           for f, c in figs if _img(folder, f))
        y = it["yolo"]
        drow = "".join(f"<tr><td>{d['n']}</td><td>{cls(d['class'])}</td><td>{d['location']}</td><td>{d['box_w_px']} × {d['box_h_px']}</td>"
                       f"<td>{d['box_area_pct']}</td><td>{d['confidence']}</td></tr>" for d in y["defects"]) \
            or '<tr><td colspan="6">No defect detected</td></tr>'
        sev = it["severity"]
        srow = "".join(f"<tr><td>{cls(b['class'])}</td><td>{b['count']}</td><td>{b['area_pct']} %</td>"
                       f"<td>≥ {b['large_area_pct']} % → higher level</td><td>{badge(b['level'])}</td>"
                       f"<td>{html.escape(b['action'])}</td></tr>" for b in sev["breakdown"])
        desc = ""
        if it.get("description"):
            desc = (f'<h4>AI description</h4><span class="label">AI-generated (Qwen3-VL) — not verified</span>'
                    f'{_md(it["description"], "x")}<p class="small">AI visual opinion of severity: {badge(it.get("ai_severity", "Not stated"))}</p>'
                    f'{_corrections(it.get("description_corrections"))}')
        healthy = (f'<p class="small">Also found: {y["healthy_panel_boxes"]} healthy panel box(es) ("Non Defective", thin green).</p>'
                   if y.get("healthy_panel_boxes") else "")
        items_html += f"""<div class="item"><h3>{html.escape(it['label'])} — rule-based severity {badge(sev['level'])}
<span class="small">({html.escape(it['pattern'])})</span></h3>
<div class="imgs">{fig_html}</div>
<h4>Detected defects (YOLO11)</h4><p class="small">Boxes in pixels on the picture. A box shows WHERE a defect is, not its exact shape.</p>
<table><tr><th>#</th><th>Type</th><th>Location</th><th>Box (px)</th><th>Box area (% of picture)</th><th>Confidence</th></tr>{drow}</table>{healthy}
{f'<h4>How the rule-based severity was decided</h4><table><tr><th>Type</th><th>Boxes</th><th>Area covered</th><th>Rule</th><th>Level</th><th>Suggested action</th></tr>{srow}</table><p class="small">{html.escape(sev["explanation"])}</p>' if srow else ''}
{depth_html(dp)}{desc}</div>"""

    def ai_block(key, title, label, prefix):
        part = ai.get(key)
        if not part:
            return ""
        edited = (hu or {}).get(key)
        if edited and edited.strip() != (part.get("text") or "").strip():
            body = (f'<div class="human"><span class="label" style="background:#e3f5e6;color:#0a5a17">Human-edited version '
                    f'({html.escape(hu.get("reviewer_name", ""))})</span>{_md(edited, prefix)}</div>'
                    f'<details><summary>Show original AI version</summary>{_md(part.get("text"), prefix)}</details>')
        else:
            body = _md(part.get("text"), prefix)
        return (f'<section><h2>{title}</h2><span class="label">{label}</span>{body}'
                f'{_corrections(part.get("corrections"))}<h4>Sources</h4>{_sources(part.get("hits", []), prefix)}'
                f'<p class="small">Question used for document search: {html.escape(part.get("question", ""))}</p></section>')

    desc_edit = ""
    if hu and hu.get("description"):
        desc_edit = (f'<section><h2>Defect description — human-edited</h2><div class="human">'
                     f'<span class="label" style="background:#e3f5e6;color:#0a5a17">Edited by {html.escape(hu.get("reviewer_name", ""))}</span>'
                     f'{_md(hu["description"], "d")}</div></section>')
    causes = ai_block("causes", "Likely causes and effect on power output",
                      "AI-suggested possible causes — general guidance, needs expert confirmation", "c")
    repair = ai_block("repair", "Inspection, cleaning &amp; repair guidance",
                      "AI guidance from solar documents (RAG) — needs expert confirmation", "r")

    if reviews:
        rows = "".join(f"<tr><td>{r['created_at']}</td><td>{html.escape(r['reviewer_name'])}</td><td>{html.escape(r['reviewer_role'])}</td>"
                       f"<td><b>{r['decision']}</b></td><td>{html.escape(r['final_severity'] or '')}</td>"
                       f"<td>{html.escape(', '.join(f'{k}: {v}' for k, v in json.loads(r['section_ratings'] or '{}').items()))}</td>"
                       f"<td>{html.escape(r['comments'] or '')}</td></tr>" for r in reviews)
        verif = (f"<table><tr><th>Date</th><th>Reviewer</th><th>Role</th><th>Decision</th><th>Final severity</th>"
                 f"<th>Section ratings</th><th>Comments</th></tr>{rows}</table>")
        flags = (hu or {}).get("triage_flags") or []
        if flags:
            verif += ("<p><b>Reviewer triage flags</b> (seen by the reviewer, not by the AI; they can only raise the "
                      "severity): " + html.escape("; ".join(flags)) + "</p>")
    else:
        verif = "<p><b>Not reviewed yet.</b> A qualified person must check this report in the 'Review &amp; Verify' tab.</p>"

    legend = "".join(f"<tr><td>{cls(c)}</td><td>{html.escape(m)}</td></tr>" for c, m in CLASS_MEANING.items())
    models = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in ai["models"].items())
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Solar panel report {ai['id']}</title><style>{CSS}</style></head>
<body><header><h1>Solar Panel Defect Inspection Report</h1>
<div class="meta">Report ID <b>{ai['id']}</b> · created {ai['created_at']} · file {html.escape(ai['file_name'])} · processing {ai.get('processing_seconds', '?')} s</div></header>
<div class="wrap">
<div class="status" style="background:{bg};border-color:{bd}">{icon} STATUS: {html.escape(status)}<small>{sub}</small></div>
<section><h2>Summary</h2>{tiles}{note}</section>
{video}
<section><h2>Detection, severity and depth</h2>
<div class="warn"><b>Depth limitation:</b> {html.escape(ai['depth_note'])}</div>{items_html}
<details><summary>What the defect types mean</summary><table>{legend}</table></details></section>
{desc_edit}{causes}{repair}
<section><h2>Human verification</h2>{verif}</section>
<section><h2>Limitations</h2><ul>
<li>{html.escape(ai['depth_note'])}</li>
<li>The detector draws BOXES, not exact shapes. Box sizes in cm are rough estimates from the guessed camera distance.</li>
<li>It was trained on 2,188 pictures resized (stretched) to 640×640; very different photos (drone, thermal, EL) may give wrong results.</li>
<li>"Defective" usually marks a whole panel that looks faulty; it does not say what the fault is.</li>
<li>Hidden faults (cell micro-cracks, hot spots, electrical faults) cannot be seen on a normal photo: use EL imaging, a thermal camera or I-V curve tests.</li>
<li>No exact power loss can be given from a photo. Any number in the AI text must come from a cited document.</li>
<li>Descriptions, causes and guidance are AI-generated and fact-checked by simple rules; a qualified PV technician must confirm everything.</li>
<li>This is an AI-assisted screening report, not a certified inspection. It does not give pass/fail decisions.</li></ul></section>
<section><h2>Models and versions</h2><table>{models}</table></section>
</div></body></html>"""


def _edge():
    for p in [os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
              os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe")]:
        if Path(p).exists():
            return p
    return None


def make_pdf(html_path, pdf_path):
    edge = _edge()
    if not edge:
        return None
    pdf_path = Path(pdf_path)
    if pdf_path.exists():
        pdf_path.unlink()
    profile = DATA / "edge_profile"
    cmd = [edge, "--headless=new", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
           f"--user-data-dir={profile}", f"--print-to-pdf={pdf_path}", Path(html_path).resolve().as_uri()]
    try:
        subprocess.run(cmd, timeout=120, capture_output=True)
    except subprocess.TimeoutExpired:
        return None
    for _ in range(20):
        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            return pdf_path
        time.sleep(0.5)
    return None


def write_report_files(report_id):
    rep = get_report(report_id)
    text = build_html(rep, get_reviews(report_id))
    folder = report_folder(report_id)
    hp = folder / "report.html"
    hp.write_text(text, encoding="utf-8")
    pdf = make_pdf(hp, folder / "report.pdf")
    return hp, pdf, text
