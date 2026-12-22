"""Build the HTML report (and PDF via Microsoft Edge headless) from a stored record + human review."""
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

from text_utils import md_to_html  # noqa: E402  (small Markdown -> HTML helper shared with run_pipeline.py)
import measure  # noqa: E402  (estimated mm sizes from Depth Pro distance)
import depth_view  # noqa: E402  (crack-only depth pictures + warning text)
from storage import (DATA, STATUS_PENDING, STATUS_REINSPECT, STATUS_REJECTED, STATUS_VERIFIED,  # noqa: E402
                     get_report, get_reviews, report_folder)

SEV_COLOURS = {"None": "#9c9c9c", "Low": "#0aac23", "Medium": "#fbb315", "High": "#f18a59", "Critical": "#dc3c3d"}
STATUS_STYLE = {  # (background, border, icon)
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
section{background:#fff;border:1px solid #e6e8eb;border-radius:8px;padding:16px 20px;margin:14px 0;page-break-inside:auto}
h2{font-size:17px;margin:0 0 10px;color:#1f3a5f;border-bottom:2px solid #e8edf3;padding-bottom:6px}
h3{font-size:15px;margin:14px 0 6px;color:#1f3a5f} h4{margin:10px 0 4px;font-size:14px}
.tiles{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.tile{background:#f4f6f9;border-radius:6px;padding:10px 12px}
.tile b{display:block;font-size:19px} .tile span{font-size:12px;color:#666}
.badge{display:inline-block;padding:2px 10px;border-radius:12px;font-weight:600;font-size:13px;color:#191919;background:#fff;border:2px solid #c8ced6}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle}
.imgs{display:grid;grid-template-columns:repeat(3,1fr);gap:10px} .imgs figure{margin:0;page-break-inside:avoid} .imgs figure.wide{grid-column:1/-1}
.imgs img{width:100%;border:1px solid #d5dbe3;border-radius:4px} figcaption{font-size:12px;color:#666;text-align:center}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0} th,td{border:1px solid #e1e5ea;padding:5px 7px;text-align:left;vertical-align:top}
th{background:#f1f4f8} tr{page-break-inside:avoid}
.warn{background:#fff8e1;border-left:5px solid #f2a600;padding:9px 13px;border-radius:4px;margin:8px 0}
.label{display:inline-block;background:#eef2ff;color:#253a8a;font-size:12px;padding:2px 8px;border-radius:4px;margin-bottom:6px}
.human{background:#f1f8f2;border-left:5px solid #0aac23;padding:8px 12px;border-radius:4px}
.small{font-size:12px;color:#666} .cite{color:#1f5fa8;text-decoration:none;font-weight:600}
details{margin-top:8px} summary{cursor:pointer;color:#1f5fa8}
.item{border-top:1px dashed #d5dbe3;padding-top:10px;margin-top:10px;page-break-inside:avoid}
@media print{body{background:#fff} section{border:none;padding:6px 0} header{-webkit-print-color-adjust:exact;print-color-adjust:exact}
 .status,.badge,.dot,.tile,th,.warn,.human,.label,.measure,.mcard,.mbadge{-webkit-print-color-adjust:exact;print-color-adjust:exact} details{display:block} details>*{display:block}
 .measure{page-break-inside:avoid}}
""" + measure.CSS


def _img(folder, name):
    p = Path(folder) / name
    if not name or not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def badge(level):
    """Severity badge: neutral background, coloured status dot, text in the normal text colour."""
    c = SEV_COLOURS.get(level, "#c8ced6")
    return (f'<span class="badge" style="border-color:{c}"><span class="dot" style="background:{c}"></span>'
            f'{html.escape(str(level))}</span>')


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

    # --- summary tiles
    tiles = f"""<div class="tiles">
<div class="tile"><b>{ai['media_type'].capitalize()}</b><span>{html.escape(ai['file_name'])}</span></div>
<div class="tile"><b>{ov['crack_count']}</b><span>cracks detected{(' (' + ov['count_note'] + ')') if ov.get('count_note') else ''}</span></div>
<div class="tile"><b>{badge(ov['rule_severity'])}</b><span>rule-based severity (from YOLO numbers)</span></div>
<div class="tile"><b>{badge(ov['ai_severity'])}</b><span>AI visual opinion (Qwen3-VL)</span></div>
<div class="tile"><b>{badge(final) if final in SEV_COLOURS else html.escape(final)}</b><span>FINAL severity (set by human reviewer)</span></div>
</div>"""
    no_crack = ""
    if ov.get("no_crack"):
        no_crack = ('<div class="warn"><b>No crack was detected.</b> The detector found no crack at confidence ≥ '
                    f'{ai["settings"]["yolo_confidence"]}. Depth and AI text steps were skipped. A person should still '
                    'look at the image — small or faint cracks can be missed.</div>')
    plan = ai.get("run_plan") or {}
    if plan.get("name") and plan["name"] != "Full":
        no_crack += f'<div class="warn"><b>{html.escape(plan["name"])} mode.</b> {html.escape(plan.get("summary", ""))}</div>'

    # --- video section
    video = ""
    if ai["media_type"] == "video":
        v = ai["video"]
        m = v["meta"]
        rows = "".join(f"<tr><td>{f['time_s']}</td><td>{f['crack_count']}</td><td>{f['area_pct']}</td>"
                       f"<td>{badge(f['level'])}</td></tr>" for f in v["frames"])
        tl = _img(folder, v.get("timeline_png", ""))
        video = f"""<section><h2>Video analysis</h2>
<p>Length {m['duration_s']} s, {m['width']}×{m['height']} px, {m['fps']} fps. Sampled {len(v['frames'])} frames
({v['sampled_fps']} per second); {v['frames_with_cracks']} frame(s) had cracks. The most severe frames
(up to 3, at least 2 s apart) were used for depth and AI steps. Overlay video file: <code>{v['overlay_video']}</code>
(in the report folder).</p>
{f'<img src="{tl}" style="width:100%">' if tl else ''}
<details><summary>Table of all sampled frames ({len(v['frames'])})</summary>
<table><tr><th>Time (s)</th><th>Cracks</th><th>Crack area %</th><th>Rule severity</th></tr>{rows}</table></details></section>"""

    # --- per item (image or top frames)
    items_html = ""
    for it in ai["items"]:
        figs = [(it["original"], "Original"), (it["overlay"], "YOLO crack overlay (red)")]
        if it.get("density"):
            figs.append((it["density"]["png"], "Crack-density heatmap (from the YOLO mask)"))
        dv = it.get("depth_view") or {}
        if dv.get("crack_only_png"):
            figs.append((dv["crack_only_png"], "Crack-only depth (Depth Pro distance on crack pixels only)"))
        elif dv.get("none_png"):
            figs.append((dv["none_png"], depth_view.NO_CRACK))
        elif it.get("depth"):                     # older reports: full-image depth map
            figs.append((it["depth"]["png"], "Depth Pro distance map"))
        fig_html = "".join(f'<figure><img src="{_img(folder, f)}"><figcaption>{c}</figcaption></figure>'
                           for f, c in figs if _img(folder, f))
        wide = [(dv.get("zoom_png"), "Zoomed crack views - Depth Pro run again on a crop around each big crack; "
                                     "green frame = result kept"),
                (dv.get("profile_png"), "Cross-section of the biggest crack (surface - crack - surface)")]
        fig_html += "".join(f'<figure class="wide"><img src="{_img(folder, f)}"><figcaption>{c}</figcaption></figure>'
                            for f, c in wide if f and _img(folder, f))
        if dv.get("crack_only_png") and it.get("depth") and _img(folder, it["depth"]["png"]):
            fig_html += (f'<figure class="small"><img src="{_img(folder, it["depth"]["png"])}">'
                         f'<figcaption>Extra: full-image Depth Pro map</figcaption></figure>')
        y = it["yolo"]
        dv_rows = {r["n"]: r for r in dv.get("cracks", [])}
        has_dv = bool(dv_rows)
        crow = "".join(f"<tr><td>{n}</td><td>{c['location']}</td><td>{c['orientation']}</td><td>{c['approx_length_px']}</td>"
                       f"<td>{c['approx_mean_width_px']}</td><td>{c['area_px']}</td><td>{c['confidence']}</td>"
                       + (f"<td>{html.escape(depth_view.table_text(dv_rows.get(n)))}</td>" if has_dv else "") + "</tr>"
                       for n, c in enumerate(y["cracks"], 1)) or '<tr><td colspan="7">No crack detected</td></tr>'
        sev = it["severity"]
        srow = "".join(f"<tr><td>{html.escape(b['label'])}</td><td>{b['value']} {b['unit']}</td>"
                       f"<td>{', '.join(f'≥{t}→{p}' for t, p in b['thresholds'])}</td><td><b>{b['points']}</b></td></tr>"
                       for b in sev["breakdown"])
        depth_html = ""
        if has_dv:
            rr = "".join(
                f"<tr><td>#{r['n']}</td><td>{r.get('difference_mm', '—')}</td><td>{r.get('surface_noise_mm', '—')}</td>"
                f"<td>{html.escape(r.get('meaning', ''))}</td><td>{html.escape(r.get('source', ''))}"
                + (f"<br><span class='small'>{html.escape(r['zoom']['why'])}</span>" if r.get("zoom") else "")
                + "</td></tr>" for r in dv["cracks"])
            depth_html += f"""<h4>Relative depth per crack — camera-distance difference</h4>
<p class="small">Crack pixels compared with a thin ring of surface right next to each crack (a flat plane is fitted to
the ring to remove camera tilt). Positive = crack area farther from the camera. Differences smaller than 2 × the
surface noise are reported as "within the noise".</p>
<table><tr><th>Crack</th><th>Difference (mm)</th><th>Surface noise (mm)</th><th>Meaning</th><th>Result used</th></tr>{rr}</table>
<div class="warn"><b>Warning:</b> {html.escape(depth_view.WARNING)}</div>"""
        elif dv.get("none_png"):
            depth_html += f'<p class="small"><b>{html.escape(depth_view.NO_CRACK)}.</b></p>'
        if it.get("depth") and it["depth"]["stats"].get("crack_region"):
            s = it["depth"]["stats"]
            depth_html += f"""<details><summary>Depth Pro — camera-to-surface distance (all cracks together)</summary>
<table><tr><th>Region</th><th>Min (m)</th><th>Mean (m)</th><th>Median (m)</th><th>Max (m)</th></tr>
<tr><td>Inside crack ({s['crack_pixels']} px)</td><td>{s['crack_region']['min_m']}</td><td>{s['crack_region']['mean_m']}</td><td>{s['crack_region']['median_m']}</td><td>{s['crack_region']['max_m']}</td></tr>
<tr><td>Surrounding surface ({s['surrounding_pixels']} px)</td><td>{s['surrounding_surface']['min_m']}</td><td>{s['surrounding_surface']['mean_m']}</td><td>{s['surrounding_surface']['median_m']}</td><td>{s['surrounding_surface']['max_m']}</td></tr></table>
<p>Difference (crack − surroundings): <b>{s['median_difference_crack_minus_surface_mm']} mm</b>, robust z = {s['robust_z_score']}
→ {html.escape(s['interpretation'])}.</p></details>"""
        try:
            depth_html = measure.html_panel(measure.estimate(folder, it)) + depth_html
        except Exception:  # noqa: BLE001 - measurements are extra
            pass
        desc = ""
        if it.get("description"):
            desc = (f'<h4>AI crack description</h4><span class="label">AI-generated (Qwen3-VL) — not verified</span>'
                    f'{_md(it["description"], "x")}<p class="small">AI visual opinion of severity: {badge(it.get("ai_severity", "Not stated"))}</p>'
                    f'{_corrections(it.get("description_corrections"))}')
        items_html += f"""<div class="item"><h3>{html.escape(it['label'])} — rule-based severity {badge(sev['level'])}
<span class="small">({html.escape(it['pattern'])})</span></h3>
<div class="imgs">{fig_html}</div>
<h4>Crack statistics (YOLO11)</h4><p class="small">Sizes in pixels as measured on the picture. Estimated sizes in millimetres are shown below (when depth was measured).</p>
<table><tr><th>#</th><th>Location</th><th>Orientation</th><th>Length (px)</th><th>Mean width (px)</th><th>Area (px)</th><th>Confidence</th>{'<th>Camera-distance diff. (mm)</th>' if has_dv else ''}</tr>{crow}</table>
{f'<h4>How the rule-based severity was calculated</h4><table><tr><th>Measurement</th><th>Value</th><th>Thresholds → points</th><th>Points</th></tr>{srow}</table><p class="small">{html.escape(sev["explanation"])}</p>' if srow else ''}
{depth_html}{desc}</div>"""

    # --- AI text sections (human-edited version shown when it exists)
    def ai_block(key, title, label, prefix):
        part = ai.get(key)
        if not part:
            return ""
        edited = (hu or {}).get(key)
        body = ""
        if edited and edited.strip() != (part.get("text") or "").strip():
            body += (f'<div class="human"><span class="label" style="background:#e3f5e6;color:#0a5a17">Human-edited version '
                     f'({html.escape(hu.get("reviewer_name", ""))})</span>{_md(edited, prefix)}</div>'
                     f'<details><summary>Show original AI version</summary>{_md(part.get("text"), prefix)}</details>')
        else:
            body += _md(part.get("text"), prefix)
        return (f'<section><h2>{title}</h2><span class="label">{label}</span>{body}'
                f'{_corrections(part.get("corrections"))}<h4>Sources</h4>{_sources(part.get("hits", []), prefix)}'
                f'<p class="small">Question used for document search: {html.escape(part.get("question", ""))}</p></section>')

    desc_edit = ""
    if hu and hu.get("description"):
        desc_edit = (f'<section><h2>Crack description — human-edited</h2><div class="human">'
                     f'<span class="label" style="background:#e3f5e6;color:#0a5a17">Edited by {html.escape(hu.get("reviewer_name", ""))}</span>'
                     f'{_md(hu["description"], "d")}</div></section>')

    causes = ai_block("causes", "Likely causes", "AI-suggested possible causes — needs expert confirmation", "c")
    repair = ai_block("repair", "Inspection & repair guidance", "AI guidance from technical documents (RAG) — needs expert confirmation", "r")

    # --- verification section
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

    models = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in ai["models"].items())
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Concrete crack report {ai['id']}</title><style>{CSS}</style></head>
<body><header><h1>Concrete Crack Inspection Report</h1>
<div class="meta">Report ID <b>{ai['id']}</b> · created {ai['created_at']} · file {html.escape(ai['file_name'])} · processing {ai.get('processing_seconds', '?')} s</div></header>
<div class="wrap">
<div class="status" style="background:{bg};border-color:{bd}">{icon} STATUS: {html.escape(status)}<small>{sub}</small></div>
<section><h2>Summary</h2>{tiles}{no_crack}</section>
{video}
<section><h2>Detection, severity and depth</h2>
<div class="warn"><b>Depth limitation:</b> {html.escape(ai['depth_note'])}</div>{items_html}</section>
{desc_edit}{causes}{repair}
<section><h2>Human verification</h2>{verif}</section>
<section><h2>Limitations</h2><ul>
<li>{html.escape(ai['depth_note'])}</li>
<li>Crack sizes are in pixels. Real sizes (mm) need a scale or camera calibration.</li>
<li>The detector can miss faint cracks or mark scratches, stains and edges as cracks.</li>
<li>Rule-based severity only uses image measurements (count, length, width, area, branching). It does not know the load, material or location of the part.</li>
<li>Descriptions, causes and guidance are AI-generated. A fact-check corrects known wrong claims, but a qualified inspector must confirm everything.</li>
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
    """Print the HTML to PDF with Microsoft Edge in headless mode (free, already on Windows)."""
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
    """(Re)build report.html and report.pdf for a report. Returns (html_path, pdf_path or None, html_text)."""
    rep = get_report(report_id)
    text = build_html(rep, get_reviews(report_id))
    folder = report_folder(report_id)
    hp = folder / "report.html"
    hp.write_text(text, encoding="utf-8")
    pdf = make_pdf(hp, folder / "report.pdf")
    return hp, pdf, text
