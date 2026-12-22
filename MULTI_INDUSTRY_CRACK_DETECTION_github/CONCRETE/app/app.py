r"""CONCRETE CRACK AI - local web application (Gradio).

Start:  double-click start_app.bat   (or: .\.venv\Scripts\python.exe app\app.py)
Tabs:   Upload & Analyse | Review & Verify | History | Dashboard | About
"""
import json
import os
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(APP))

import storage  # noqa: E402  (creates the data folder + database)
from storage import (ALL_STATUSES, CONFIG, DATA, STATUS_PENDING, disk_free_gb, get_report,  # noqa: E402
                     list_reports, save_review, stats)

# Gradio's temporary upload folder -> data drive (C: is almost full)
os.environ.setdefault("GRADIO_TEMP_DIR", str(DATA / "tmp"))
(DATA / "tmp").mkdir(exist_ok=True)

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import (SEV_COLOURS, FriendlyError, check_upload, friendly, preview_image,  # noqa: E402
                      video_meta)  # (light: no PyTorch)
import fetch_link  # noqa: E402
import measure  # noqa: E402  (estimated mm sizes; numpy/OpenCV only)
import depth_view  # noqa: E402  (crack-only depth pictures; numpy/OpenCV only)
from report import write_report_files  # noqa: E402
from severity import load_rules  # noqa: E402
import hardware  # noqa: E402  (GPU / memory check without PyTorch)
from html import escape as html_escape  # noqa: E402

PLAN = hardware.plan(CONFIG)
TIME_HINT = {"Full": "About 1 minute for a photo, 3–6 minutes for a video.",
             "Standard": "About 1 minute for a photo, a few minutes for a video.",
             "Quick": "A few seconds for a photo, about 1–2 minutes for a video."}[PLAN["name"]]
if PLAN["depth"] == "cpu":
    TIME_HINT = "About 2–4 minutes for a photo (Depth Pro runs on the processor)."

LEVELS = ["None", "Low", "Medium", "High", "Critical"]
RATINGS = ["Correct", "Partly correct", "Incorrect"]
SECTIONS = ["Crack detection", "Depth", "Rule-based severity", "Description", "Likely causes", "Repair guidance"]
# Reviewer triage flags (concrete): things a PERSON sees on site / in the photo. The AI does NOT set them.
# A ticked flag can only RAISE the final severity to at least the level shown, never lower it.
TRIAGE_FLAGS = {
    "Spalling (pieces of concrete broken off)": "Medium",
    "Rust stains / corrosion marks": "Medium",
    "Exposed reinforcement (steel bars visible)": "High",
    "Displacement / offset across the crack": "High",
    "Crushing of concrete": "Critical",
    "Immediate hazard (falling pieces, instability)": "Critical",
}
TABLE_COLS = ["Image / frame", "#", "Location", "Orientation", "≈ Length mm", "≈ Width mm", "Length px",
              "Width px", "Area px", "Confidence", "Camera-distance diff. mm", "Rule severity"]
# Always open in light mode (matches the printed reports; tiles are designed for a light page)
FORCE_LIGHT = ("<script>if(!location.search.includes('__theme')){const u=new URL(location.href);"
               "u.searchParams.set('__theme','light');location.replace(u.href);}</script>")
# Drop a picture ANYWHERE on the page (from File Explorer, the desktop or another website), or paste one
# with Ctrl+V. Files go into a hidden upload box (#drop_in); web pictures/links go into the link box
# (#link_box) and the "Load link" button (#link_go) downloads them on this computer.
DROP_JS = r"""<script>
(function(){
  if (window.__scDrop) return; window.__scDrop = true;
  function q(s){ return document.querySelector(s); }
  function upTab(){
    const b=[...document.querySelectorAll('button[role="tab"]')].find(x=>x.textContent.includes('Upload'));
    if(b && b.getAttribute('aria-selected')!=='true') b.click();
  }
  function sendFile(file){
    upTab();
    setTimeout(function(){
      const inp=q('#drop_in input[type=file]'); if(!inp) return;
      const dt=new DataTransfer(); dt.items.add(file); inp.files=dt.files;
      inp.dispatchEvent(new Event('change',{bubbles:true}));
    },150);
  }
  function sendUrl(u){
    upTab();
    setTimeout(function(){
      const ta=q('#link_box textarea') || q('#link_box input'); if(!ta) return;
      const setter=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(ta),'value').set;
      setter.call(ta,u); ta.dispatchEvent(new Event('input',{bubbles:true}));
      setTimeout(function(){ const b=q('#link_go'); if(b) b.click(); },250);
    },150);
  }
  function urlFrom(dt){
    let u='';
    const h=dt.getData('text/html');
    if(h){ const m=h.match(/<img[^>]+src\s*=\s*["']([^"']+)["']/i);
           if(m && /^(https?:|data:image|\/\/)/i.test(m[1])) u=m[1].replace(/&amp;/g,'&'); }
    if(!u){ u=(dt.getData('text/uri-list')||'').split(/\r?\n/).map(s=>s.trim()).find(s=>s && s[0]!=='#') || ''; }
    if(!u){ const t=(dt.getData('text/plain')||'').trim();
            if(/^(https?:\/\/|data:(image|video)\/)/i.test(t) && !/\s/.test(t)) u=t; }
    return u;
  }
  let depth=0;
  function hasDrop(e){ const t=e.dataTransfer && e.dataTransfer.types; return t && [...t].some(x=>x==='Files'||x==='text/uri-list'||x==='text/html'); }
  function endDrag(){ depth=0; document.body.classList.remove('sc-dragging'); }
  document.addEventListener('dragenter', function(e){ if(hasDrop(e)){ depth++; document.body.classList.add('sc-dragging'); } }, true);
  document.addEventListener('dragleave', function(){ depth=Math.max(0,depth-1); if(!depth) endDrag(); }, true);
  document.addEventListener('dragend', endDrag, true);
  document.addEventListener('dragover', function(e){ if(hasDrop(e)) e.preventDefault(); }, false);
  document.addEventListener('drop', function(e){
    endDrag();
    const dt=e.dataTransfer; if(!dt) return;
    if(dt.files && dt.files.length){ e.preventDefault(); e.stopPropagation(); sendFile(dt.files[0]); return; }
    const u=urlFrom(dt);
    if(u){ e.preventDefault(); e.stopPropagation(); sendUrl(u); }
  }, true);
  document.addEventListener('paste', function(e){
    const cd=e.clipboardData; if(!cd) return;
    const files=[...(cd.files||[])];
    if(files.length){ e.preventDefault(); sendFile(files[0]); return; }
    const t=e.target, inLink=t && t.closest && t.closest('#link_box');
    const typing=t && (t.tagName==='TEXTAREA'||t.tagName==='INPUT'||t.isContentEditable);
    if(typing && !inLink) return;
    const u=urlFrom(cd);
    if(u){ e.preventDefault(); sendUrl(u); }
  }, true);
  document.addEventListener('DOMContentLoaded', function(){
    const d=document.createElement('div'); d.id='drop_overlay';
    d.textContent='Drop the picture or video anywhere to analyse it'; document.body.appendChild(d);
  });
  if(document.readyState!=='loading'){ const d=document.createElement('div'); d.id='drop_overlay';
    d.textContent='Drop the picture or video anywhere to analyse it'; document.body.appendChild(d); }
})();
</script>"""


# ----------------------------------------------------------------------------- small helpers
def disk_warning():
    msgs = []
    lim = CONFIG["low_disk_warning_gb"]
    c, d = disk_free_gb("C:\\"), disk_free_gb(str(DATA))
    if c is not None and c < lim:
        msgs.append(f"⚠️ **Drive C: has only {c} GB free.** Windows needs free space on C: for memory. "
                    "Please delete or move some files from C: — otherwise the AI steps may fail.")
    if d is not None and d < lim:
        msgs.append(f"⚠️ **The data drive has only {d} GB free.** New reports may not be saved.")
    return "\n\n".join(msgs)


def report_iframe(report_id, height=900):
    if not report_id:
        return "<div style='padding:30px;color:#666'>No report selected.</div>"
    p = Path(get_report(report_id)["folder"]) / "report.html"
    if not p.exists():
        write_report_files(report_id)
    url = f"/gradio_api/file={p.as_posix()}?v={int(time.time())}"
    return (f'<iframe src="{url}" style="width:100%;height:{height}px;border:1px solid #d5dbe3;'
            f'border-radius:8px;background:#fff"></iframe>')


def report_files(report_id):
    if not report_id:
        return None
    f = Path(get_report(report_id)["folder"])
    out = [str(f / "report.html")]
    if (f / "report.pdf").exists():
        out.append(str(f / "report.pdf"))
    if (f / "overlay_video.mp4").exists():
        out.append(str(f / "overlay_video.mp4"))
    return out


def dot(level):
    c = SEV_COLOURS.get(level, "#c8ced6")
    return (f'<span style="display:inline-flex;align-items:center;gap:6px;border:2px solid {c};border-radius:12px;'
            f'padding:1px 10px;font-weight:600;background:#fff;color:#191919">'
            f'<span style="width:10px;height:10px;border-radius:50%;background:{c};display:inline-block"></span>{level}</span>')


def report_choices(statuses=None):
    rows = list_reports()
    if statuses:
        rows = [r for r in rows if r["status"] in statuses] + [r for r in rows if r["status"] not in statuses]
    return [(f"{r['id']} — {r['file_name']} — {r['status']}", r["id"]) for r in rows]


# ----------------------------------------------------------------------------- tab 1: upload & analyse
def on_upload(path):
    if not path:
        return (gr.update(value=None, visible=False), gr.update(value=None, visible=False),
                "", gr.update(visible=False), gr.update(interactive=False))
    mt, msg = check_upload(path)
    if msg:
        return (gr.update(value=None, visible=False), gr.update(value=None, visible=False),
                f"❌ {msg}", gr.update(visible=False), gr.update(interactive=False))
    if mt == "image":
        try:
            prev, info = preview_image(path, DATA / "tmp" / "preview")
        except Exception as e:
            return (gr.update(value=None, visible=False), gr.update(value=None, visible=False),
                    f"❌ {friendly(e)}", gr.update(visible=False), gr.update(interactive=False))
        fmt = f" ({info['format']})" if info.get("format") else ""
        anim = (f" It is animated ({info['frames']} frames) — only the **first frame** will be checked."
                if info.get("frames", 1) > 1 else "")
        return (gr.update(value=prev, visible=True), gr.update(value=None, visible=False),
                f"✅ Image ready: **{Path(path).name}**{fmt}.{anim} Press **Analyse**.", gr.update(visible=False),
                gr.update(interactive=True))
    m = video_meta(path)
    note = "" if Path(path).suffix.lower() == ".mp4" else " (The preview may not play for this format — the analysis still works.)"
    return (gr.update(value=None, visible=False), gr.update(value=path, visible=True),
            f"✅ Video ready: **{Path(path).name}** — {m['duration_s']:.0f} s, {m['width']}×{m['height']}.{note} "
            f"Choose how many frames per second to check, then press **Analyse**.", gr.update(visible=True),
            gr.update(interactive=True))


def on_drop_file(path):
    """A file dropped anywhere on the page / pasted with Ctrl+V: move it into the main upload box."""
    if not path:
        return gr.update(), gr.update()
    return path, None


def on_link(url):
    """Download a picture/video from a web link (or a dragged web picture) and put it in the upload box."""
    try:
        p = fetch_link.fetch(url, DATA / "tmp" / "downloads", CONFIG)
    except FriendlyError as e:
        return gr.update(), f"❌ {e}", gr.update()
    except Exception as e:
        return gr.update(), f"❌ The link could not be loaded: {friendly(e)}", gr.update()
    return str(p), gr.update(), ""


SEV_ADVICE = {"None": "No crack found by the detector. A person should still look at the picture.",
              "Low": "Small crack(s). Record and monitor at the next inspection.",
              "Medium": "Noticeable crack(s). Plan a closer inspection by a qualified inspector.",
              "High": "Serious crack(s). Arrange an inspection by a qualified inspector soon.",
              "Critical": "Very serious crack(s). Get a qualified inspector to check this as soon as possible."}

EMPTY_RESULTS = """<div class='empty'><div class='big'>🔎</div>
<div class='etitle'>Your results will appear here</div>
<div>Add a photo or video on the left, then press <b>Analyse</b>.</div>
<div class='esteps'><span>🟦 Cracks marked in red</span><span>📏 Estimated sizes in mm</span>
<span>🌈 Depth map</span><span>📝 AI description, causes &amp; repair</span><span>📄 HTML + PDF report</span></div></div>"""


def _items_measures(rec, folder):
    out = []
    for it in rec["items"]:
        try:
            m = measure.estimate(folder, it)
        except Exception:  # noqa: BLE001
            m = None
        out.append((it, m))
    return out


def summary_html(rec, folder=None):
    ov = rec["overall"]
    lvl = ov["rule_severity"]
    col = SEV_COLOURS.get(lvl, "#9c9c9c")
    banner = (f"<div class='sevbanner' style='border-left-color:{col}'>"
              f"<div class='sevname'><span class='sevdot' style='background:{col}'></span>Severity (rule-based): {lvl}</div>"
              f"<div class='sevadvice'>{SEV_ADVICE.get(lvl, '')}</div></div>")
    longest = ""
    if folder is not None:
        ms = [m for _, m in _items_measures(rec, folder) if m]
        if ms:
            longest = (f"<div class='stile'><div class='sico'>📏</div><b>≈ {max(m['longest_mm'] for m in ms):.0f} mm</b>"
                       f"<span>longest crack (estimate)</span></div>"
                       f"<div class='stile'><div class='sico'>↔️</div><b>≈ {max(m['widest_mm'] for m in ms):.1f} mm</b>"
                       f"<span>widest crack (estimate)</span></div>")
    extra = ""
    if rec["media_type"] == "video":
        v = rec["video"]
        extra = (f"<div class='stile'><div class='sico'>🎞️</div><b>{v['frames_with_cracks']} / {len(v['frames'])}</b>"
                 f"<span>video frames with cracks</span></div>")
    return f"""{banner}<div class='sgrid'>
<div class='stile'><div class='sico'>🧩</div><b>{ov['crack_count']}</b><span>crack(s) found{(' (most in one frame)' if rec['media_type'] == 'video' else '')}</span></div>{extra}{longest}
<div class='stile'><div class='sico'>🤖</div><b>{dot(ov['ai_severity'])}</b><span>AI visual opinion (Qwen)</span></div>
<div class='stile'><div class='sico'>⏳</div><b>Pending</b><span>needs human verification</span></div>
<div class='stile'><div class='sico'>⏱️</div><b>{rec['processing_seconds']} s</b><span>analysis time</span></div>
</div><div class='rid'>Report ID: <code>{rec['id']}</code></div>"""


def measure_html(rec, folder):
    parts = []
    for it, m in _items_measures(rec, folder):
        if m:
            head = f"<div class='mitem'>{it['label']}</div>" if rec["media_type"] == "video" else ""
            parts.append(head + measure.html_panel(m))
    if parts:
        return "".join(parts)
    if rec["overall"].get("no_crack"):
        return "<div class='empty small-empty'>📏 No crack was found, so there is nothing to measure.</div>"
    return "<div class='empty small-empty'>📏 Measurements are not available for this report (no depth result).</div>"


def run_worker(path, fps, progress):
    """Run the analysis in a separate Python process (app/worker.py) and pass its progress to the page.
    When that process ends, all model memory goes back to Windows - even after an error."""
    import subprocess
    mt, msg = check_upload(path)
    if msg:
        raise FriendlyError(msg)
    progress(0.0, desc="Starting the analysis")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen([sys.executable, "-u", str(APP / "worker.py"), str(path), str(fps or "")],
                            stdout=subprocess.PIPE, stderr=None, text=True, encoding="utf-8", errors="replace",
                            env=env, cwd=str(ROOT))
    result, error = None, None
    for line in proc.stdout:
        if not line.startswith("@@WORKER@@ "):
            print(line, end="")          # model messages -> the black console window
            continue
        m = json.loads(line[len("@@WORKER@@ "):])
        if m["kind"] == "progress":
            progress(m["frac"], desc=m["desc"])
        elif m["kind"] == "result":
            result = m["id"]
        elif m["kind"] == "error":
            error = m["message"]
    proc.wait()
    if error:
        raise FriendlyError(error)
    if not result:
        raise FriendlyError("The analysis stopped unexpectedly (most likely the computer ran out of memory). "
                            "Close other programs (web browser tabs, other apps) and try again.")
    return result


def run_analysis(path, fps, progress=gr.Progress()):
    # outputs: status, summary, gallery, table, out_vid, rep_view, downloads, rv_pick, last_report, measure, results
    empty = (EMPTY_RESULTS, None, None, gr.update(value=None, visible=False), report_iframe(None), None,
             gr.update(choices=report_choices([STATUS_PENDING])), "", "", gr.update(visible=False))
    if not path:
        return ("❌ Please choose an image or a video first.", *empty)
    try:
        rid = run_worker(path, fps, progress)
    except FriendlyError as e:
        return (f"❌ {e}", *empty)
    except Exception as e:  # noqa: BLE001 - show a friendly message, keep the app running
        import traceback
        traceback.print_exc()
        return (f"❌ {friendly(e)}", *empty)
    rep = get_report(rid)
    rec = rep["ai"]
    folder = Path(rep["folder"])
    gallery = []
    for it in rec["items"]:
        gallery.append((str(folder / it["overlay"]), f"{it['label']} — cracks marked in red"))
        if it.get("density"):
            gallery.append((str(folder / it["density"]["png"]),
                            f"{it['label']} — crack-density heatmap (red = most crack pixels nearby)"))
        dv = it.get("depth_view") or {}
        if dv.get("crack_only_png"):
            gallery.append((str(folder / dv["crack_only_png"]),
                            f"{it['label']} — crack-only depth (distance from camera, crack pixels only)"))
            if dv.get("zoom_png"):
                gallery.append((str(folder / dv["zoom_png"]), f"{it['label']} — zoomed crack views (green = kept)"))
            if dv.get("profile_png"):
                gallery.append((str(folder / dv["profile_png"]), f"{it['label']} — cross-section of the biggest crack"))
        elif dv.get("none_png"):
            gallery.append((str(folder / dv["none_png"]), f"{it['label']} — {depth_view.NO_CRACK}"))
        gallery.append((str(folder / it["original"]), f"{it['label']} — original"))
        if it.get("depth"):
            gallery.append((str(folder / it["depth"]["png"]),
                            f"{it['label']} — extra: full-image depth map (distance from camera)"))
    ms = dict((it["k"], m) for it, m in _items_measures(rec, folder))
    rows = []
    for it in rec["items"]:
        m = ms.get(it["k"])
        dvr = {r["n"]: r for r in (it.get("depth_view") or {}).get("cracks", [])}
        for n, c in enumerate(it["yolo"]["cracks"], 1):
            mc = m["cracks"][n - 1] if m and len(m["cracks"]) >= n else {}
            rows.append([it["label"], n, c["location"], c["orientation"], mc.get("length_mm", "—"),
                         mc.get("width_mm", "—"), c["approx_length_px"], c["approx_mean_width_px"],
                         c["area_px"], c["confidence"], depth_view.table_text(dvr.get(n)), it["severity"]["level"]])
    df = pd.DataFrame(rows, columns=TABLE_COLS)
    vid = gr.update(visible=False, value=None)
    if rec["media_type"] == "video":
        vid = gr.update(visible=True, value=str(folder / rec["video"]["overlay_video"]))
    msg = (f"✅ **Analysis finished.** Report **{rec['id']}** is saved and waits for a person to check it in "
           "**✅ Review & Verify**.")
    if rec["overall"].get("no_crack"):
        msg = f"ℹ️ **No crack detected.** Report **{rec['id']}** is saved — you can still review and verify it."
    return (msg, summary_html(rec, folder), gallery, df, vid, report_iframe(rec["id"]), report_files(rec["id"]),
            gr.update(choices=report_choices([STATUS_PENDING]), value=rec["id"]), rec["id"],
            measure_html(rec, folder), gr.update(visible=True))


# ----------------------------------------------------------------------------- tab 2: review
def load_for_review(report_id):
    if not report_id:
        return (report_iframe(None), "", "", "", "Low", "", *[None] * len(SECTIONS), None, "", [])
    rep = get_report(report_id)
    ai, hu = rep["ai"], rep["human"] or {}
    desc_ai = "\n\n".join(f"### {it['label']}\n{it['description']}" for it in ai["items"] if it.get("description"))
    if not desc_ai:
        desc_ai = "No crack was detected, so no AI description was made."
    ratings = hu.get("section_ratings", {})
    info = (f"**{report_id}** — {ai['file_name']} — status **{rep['status']}**"
            + (f" (last decision by {rep['reviewer']} on {rep['reviewed_at']})" if rep["reviewer"] else ""))
    return (report_iframe(report_id, 1000), hu.get("description", desc_ai),
            hu.get("causes", (ai.get("causes") or {}).get("text", "No crack detected — no causes suggested.")),
            hu.get("repair", (ai.get("repair") or {}).get("text", "No crack detected — no repair guidance.")),
            rep["final_severity"] or ai["overall"]["rule_severity"], hu.get("comments", ""),
            *[ratings.get(s) for s in SECTIONS], report_files(report_id), info, hu.get("triage_flags", []))


def submit_review(decision, report_id, name, role, desc, causes, repair, final_sev, comments, *rest):
    ratings = rest[:len(SECTIONS)]
    flags = [f for f in (rest[len(SECTIONS)] if len(rest) > len(SECTIONS) else None) or [] if f in TRIAGE_FLAGS]
    raised = ""
    if flags and final_sev:
        need = max((TRIAGE_FLAGS[f] for f in flags), key=LEVELS.index)
        if LEVELS.index(final_sev) < LEVELS.index(need):
            raised = (f" Final severity was raised from **{final_sev}** to **{need}** because of the triage flag(s) "
                      f"you ticked ({', '.join(flags)}).")
            final_sev = need
    if not report_id:
        return "❌ Please choose a report first.", gr.update(), gr.update(), gr.update()
    if not (name or "").strip() or not (role or "").strip():
        return "❌ Please type the reviewer's **name** and **role** — they are required.", gr.update(), gr.update(), gr.update()
    rmap = dict(zip(SECTIONS, ratings))
    if decision == "APPROVE" and any(v is None for v in rmap.values()):
        missing = ", ".join(s for s, v in rmap.items() if v is None)
        return (f"❌ To **approve**, please rate every section (missing: {missing}).", gr.update(), gr.update(),
                gr.update())
    if decision == "APPROVE" and not final_sev:
        return "❌ Please choose the **final severity**.", gr.update(), gr.update(), gr.update()
    rep = get_report(report_id)
    ai = rep["ai"]
    edited = {"description": desc, "causes": causes, "repair": repair, "triage_flags": flags}
    # keep only fields the reviewer actually has (no crack -> no causes/repair)
    if not ai.get("causes"):
        edited.pop("causes")
    if not ai.get("repair"):
        edited.pop("repair")
    try:
        save_review(report_id, name.strip(), role.strip(), decision, final_sev,
                    {k: v for k, v in rmap.items() if v}, edited, comments or "")
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return f"❌ The review could not be saved. {friendly(e)}", gr.update(), gr.update(), gr.update()
    try:
        write_report_files(report_id)
    except Exception as e:  # noqa: BLE001 - review is saved; only the files failed
        import traceback
        traceback.print_exc()
        return (f"⚠️ The review was saved, but the HTML/PDF files could not be updated: {friendly(e)}",
                report_iframe(report_id, 1000), report_files(report_id), gr.update())
    status = storage.DECISION_TO_STATUS[decision]
    msg = {"APPROVE": f"✅ Report **{report_id}** is now **VERIFIED** by {name}.",
           "REJECT": f"✖ Report **{report_id}** was **REJECTED**. It can be reviewed again later.",
           "NEEDS RE-INSPECTION": f"↻ Report **{report_id}** is marked **NEEDS RE-INSPECTION**."}[decision]
    return (msg + raised + " The HTML and PDF were updated.", report_iframe(report_id, 1000), report_files(report_id),
            gr.update(choices=report_choices([STATUS_PENDING]), value=report_id))


# ----------------------------------------------------------------------------- tab 3: history
def history_table(search, status, severity, dfrom, dto):
    rows = list_reports(search or "", status, severity, dfrom or "", dto or "")
    data = [[str(r["created_at"])[:16], r["id"], r["file_name"], r["media_type"], r["crack_count"], r["rule_severity"],
             r["final_severity"] or "—", r["status"], r["reviewer"] or "—"] for r in rows]
    df = pd.DataFrame(data, columns=["Date", "Report ID", "File", "Type", "Cracks", "Rule severity",
                                     "Final severity", "Status", "Reviewer"])
    ids = [(f"{r['id']} — {r['file_name']}", r["id"]) for r in rows]
    return df, gr.update(choices=ids, value=ids[0][1] if ids else None), f"{len(rows)} report(s) found."


def history_select(df, evt: gr.SelectData):
    try:
        return df.iloc[evt.index[0]]["Report ID"]
    except Exception:  # noqa: BLE001
        return gr.update()


def history_open(report_id):
    return report_iframe(report_id, 900), report_files(report_id)


def to_review(report_id):
    return gr.Tabs(selected="review"), gr.update(choices=report_choices([STATUS_PENDING]), value=report_id)


# ----------------------------------------------------------------------------- tab 4: dashboard
def dashboard():
    s = stats()
    st = s["by_status"]
    sev = s["by_severity"]

    def tile(v, label, icon=""):
        return f"<div class='tile big'><b>{icon} {v}</b><span>{label}</span></div>"

    top = "".join([tile(s["total"], "total inspections"), tile(s["cracks"], "total cracks detected"),
                   tile(s["by_media"].get("image", 0), "images"), tile(s["by_media"].get("video", 0), "videos")])
    status = "".join([tile(st.get(storage.STATUS_VERIFIED, 0), "Verified", "✔"),
                      tile(st.get(STATUS_PENDING, 0), "Pending verification", "⏳"),
                      tile(st.get(storage.STATUS_REJECTED, 0), "Rejected", "✖"),
                      tile(st.get(storage.STATUS_REINSPECT, 0), "Needs re-inspection", "↻")])
    mx = max([sev.get(lv, 0) for lv in LEVELS] + [1])
    bars = "".join(
        f"<div class='barrow'><div class='barlabel'>{dot(lv)}</div>"
        f"<div class='bartrack'><div class='bar' style='width:{100 * sev.get(lv, 0) / mx:.1f}%;background:{SEV_COLOURS[lv]}'></div></div>"
        f"<div class='barval'>{sev.get(lv, 0)}</div></div>" for lv in LEVELS)
    c, d = disk_free_gb("C:\\"), disk_free_gb(str(DATA))
    return f"""<h3>Inspections</h3><div class='tiles4'>{top}</div>
<h3>Verification status</h3><div class='tiles4'>{status}</div>
<h3>Severity (final severity if reviewed, otherwise rule-based)</h3><div class='bars'>{bars}</div>
<p class='small'>Free disk space — C: {c} GB · data drive ({DATA}): {d} GB</p>"""


# ----------------------------------------------------------------------------- tab 5: about
def about_md():
    rules = load_rules()
    rows = "\n".join(f"| {m['label']} | " + ", ".join(f"≥ {t} → {p} pt" for t, p in m["thresholds"]) + " |"
                     for m in rules["metrics"].values())
    levels = ", ".join(f"**{lv['name']}** ≥ {lv['min_score']} points" for lv in rules["levels"])
    over = " ".join(f"Override: {o['reason']} → at least **{o['min_level']}**." for o in rules.get("overrides", []))
    flags = "\n".join(f"- {f} → at least **{lv}**" for f, lv in TRIAGE_FLAGS.items())
    facts = "\n".join(f"- **{r['id']}** — {r['why']}"
                      for r in json.loads((APP / 'fact_rules.json').read_text(encoding='utf-8'))["rules"])
    return f"""
## How it works
1. **Crack detection** — YOLO segmentation model (`{Path(CONFIG['yolo_checkpoint']).name}`) finds cracks and measures them in pixels.
   For videos, frames are checked at the chosen rate; the 3 most severe frames (≥ 2 s apart) go to the next steps.
2. **Depth** — Apple Depth Pro estimates the **distance from the camera** to the surface.
   ⚠️ It does **not** measure how deep a crack goes into the concrete. Real crack depth needs other methods (for example ultrasonic pulse velocity, impact-echo or a core).
3. **Severity** — calculated by **rules** from the YOLO numbers (not by the AI). Qwen's opinion is shown separately as an *AI visual opinion*. **A human sets the final severity.**
4. **AI information** — Qwen3-VL-2B (4-bit, local) writes a description, *possible* causes and repair guidance, using passages found in the technical documents (RAG, with document + page).
5. **Fact-check** — known wrong claims are corrected automatically (rules below).
6. **Human verification** — a reviewer checks every section and approves, rejects or asks for re-inspection. Only approved reports are **VERIFIED**.

## Severity rule (`app/severity_rules.json`, version {rules.get('version')})
| Measurement | Points |
|---|---|
{rows}

Points are added up: {levels}. {over}
Sizes are scaled to a 512-pixel image so large and small photos are treated alike.

## Reviewer triage flags
The reviewer can tick what they see on the concrete. A ticked flag can only **raise** the final severity, never lower it.
The AI never sets these flags.
{flags}

## Fact-check rules (`app/fact_rules.json`)
{facts}

## Where data is stored
`{DATA}` — database `concrete_crack_app.db` and one folder per report in `reports\\` (upload, images, video, report.html, report.pdf, AI and human versions).

## Limitations
- Crack sizes are measured in **pixels**. The **≈ mm sizes are estimates** made from Depth Pro's guessed camera
  distance and focal length (shown as ±30 %). For exact sizes, put a ruler or coin in the photo.
- How deep a crack goes **into** the concrete cannot be measured from a photo — that needs other methods (e.g. ultrasonic pulse velocity, impact-echo or a core).
- The detector was trained on photos of **concrete walls** (CrackSeg9k: Rissbilder, Volker and crack-free walls).
  It may work less well on other surfaces (asphalt, tiles, masonry, very rough or wet concrete) and very different photos.
- The detector can miss faint cracks or mistake joints, formwork lines, stains, holes or edges for cracks.
- The AI text can be wrong even after the fact-check. **Everything must be confirmed by a qualified inspector.**
- This is a screening tool, **not** a certified inspection, and it gives **no pass/fail decisions**.
"""


# ----------------------------------------------------------------------------- layout
HERO = """<div id="hero">
<div class="hero-top"><div class="logo">🔩</div><div>
<h1>Concrete Crack AI</h1>
<p>Find cracks in photos and videos of concrete, estimate their size, and get an AI report that a person checks.</p>
</div></div>
<div class="chips"><span class="chip">🔒 Runs 100 % on this laptop</span><span class="chip">🧠 YOLO11 · Depth Pro · Qwen3-VL</span>
<span class="chip">📏 Estimated sizes in mm</span><span class="chip">👤 Human-verified reports</span></div>
<div class="steps">
<div class="step"><span>1</span><b>Upload</b>photo or video</div>
<div class="step"><span>2</span><b>Analyse</b>cracks, size, depth, AI text</div>
<div class="step"><span>3</span><b>Review</b>a person approves</div>
<div class="step"><span>4</span><b>Report</b>HTML + PDF</div>
</div></div>"""

CSS = """
/* ---------- page */
.gradio-container{max-width:1360px !important;margin:0 auto !important}
body,.gradio-container{background:#eef2f8 !important}
#hero{background:linear-gradient(120deg,#0d2350 0%,#163f9e 55%,#2a7bf0 100%);border-radius:20px;padding:22px 28px 18px;
  color:#fff;box-shadow:0 10px 30px rgba(18,50,130,.28);margin-bottom:6px}
#hero .hero-top{display:flex;gap:16px;align-items:center}
#hero .logo{font-size:40px;background:rgba(255,255,255,.14);border-radius:16px;width:64px;height:64px;display:flex;
  align-items:center;justify-content:center;flex:none}
#hero h1{color:#fff !important;font-size:30px;margin:0;letter-spacing:.3px}
#hero p{color:#d6e4ff;margin:4px 0 0;font-size:15px}
#hero .chips{margin-top:14px}
#hero .chip{display:inline-block;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.28);border-radius:20px;
  padding:4px 12px;font-size:13px;margin:0 6px 6px 0;color:#fff}
#hero .steps{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:10px}
#hero .step{background:rgba(255,255,255,.10);border-radius:12px;padding:8px 12px;font-size:12.5px;color:#d6e4ff}
#hero .step span{display:inline-flex;width:22px;height:22px;border-radius:50%;background:#fff;color:#163f9e;font-weight:700;
  align-items:center;justify-content:center;margin-right:6px;font-size:12px}
#hero .step b{color:#fff;font-size:15px;margin-right:6px}
@media (max-width:800px){#hero .steps{grid-template-columns:repeat(2,1fr)}}
/* ---------- main tabs */
#maintabs > .tab-wrapper button, #maintabs > div > button[role=tab]{font-size:15px !important;font-weight:600 !important;padding:10px 16px !important}
.tabintro{background:#fff;border:1px solid #dfe6f2;border-left:5px solid #2a7bf0;border-radius:12px;padding:10px 14px;color:#33415c;margin-bottom:4px}
/* ---------- cards */
.card{background:#fff !important;border:1px solid #e0e7f2 !important;border-radius:18px !important;padding:16px !important;
  box-shadow:0 4px 16px rgba(20,50,110,.06) !important}
.sec-title{font-weight:700;font-size:18px;color:#14336b;display:flex;align-items:center;gap:8px;margin-bottom:2px}
.sec-title .num{display:inline-flex;width:28px;height:28px;border-radius:50%;background:linear-gradient(135deg,#1b4fd8,#2a7bf0);
  color:#fff;align-items:center;justify-content:center;font-size:14px}
.hint{font-size:12.5px;color:#5b667a;line-height:1.6}
#upload_box{border:2px dashed #8fb3f5 !important;background:#f5f9ff !important;border-radius:14px !important}
#upload_box:hover{background:#edf4ff !important;border-color:#2a7bf0 !important}
#go_btn{background:linear-gradient(90deg,#1b4fd8,#2a7bf0) !important;color:#fff !important;font-size:19px !important;
  border:none !important;border-radius:14px !important;min-height:54px;box-shadow:0 6px 16px rgba(27,79,216,.35)}
#go_btn:hover{filter:brightness(1.07)}
#go_btn:disabled{background:#c5d3ea !important;box-shadow:none !important;cursor:not-allowed}
#link_go{border-radius:10px !important}
#status_msg{font-size:15px}
/* ---------- results */
.empty{text-align:center;padding:46px 20px;color:#5b667a;border:2px dashed #d3def0;border-radius:16px;background:#fafcff}
.empty .big{font-size:52px;margin-bottom:6px}
.empty .etitle{font-size:19px;font-weight:700;color:#14336b;margin-bottom:4px}
.empty .esteps{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:16px}
.empty .esteps span{background:#fff;border:1px solid #e0e7f2;border-radius:20px;padding:5px 12px;font-size:13px}
.small-empty{padding:24px}
.sevbanner{background:#fff;border:1px solid #e3e9f3;border-left:8px solid;border-radius:14px;padding:12px 16px;margin:6px 0 10px}
.sevname{font-size:20px;font-weight:700;color:#191919;display:flex;align-items:center;gap:8px}
.sevdot{width:14px;height:14px;border-radius:50%;display:inline-block}
.sevadvice{color:#4a5568;margin-top:2px}
.sgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}
.stile{background:#f7f9fd;border:1px solid #e3e9f3;border-radius:12px;padding:10px 12px}
.stile .sico{font-size:18px}
.stile b{display:block;font-size:20px;color:#191919;margin-top:2px}
.stile span{font-size:12px;color:#5b667a}
.rid{font-size:12px;color:#5b667a;margin:8px 0 2px}
.mitem{font-weight:700;color:#14336b;margin-top:10px}
.diskwarn{background:#fff6dd;border-left:6px solid #f2a600;border-radius:10px;padding:4px 12px}
""" + measure.CSS + """
.tile{background:#fff;border:1px solid #e0e7f2;border-radius:14px;padding:12px 16px;box-shadow:0 2px 8px rgba(20,50,110,.05)}
.tile b{display:block;font-size:18px;color:#191919} .tile span{font-size:12px;color:#666}
.tile.big b{font-size:26px}
.tiles4{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.bars{display:flex;flex-direction:column;gap:8px;max-width:760px}
.barrow{display:grid;grid-template-columns:130px 1fr 50px;align-items:center;gap:10px}
.bartrack{background:#f1f3f6;border-radius:4px;height:18px}
.bar{height:18px;border-radius:0 4px 4px 0}
/* table headers: wrap between words only, never inside a word */
table th, table th *, [role=columnheader], [role=columnheader] *{word-break:normal !important;
  overflow-wrap:normal !important;hyphens:none !important}
.barval{font-weight:600;color:#191919}
.small{font-size:12px;color:#666}
#title h1{margin-bottom:0}
footer{display:none !important}
#drop_in{display:none !important}
#drop_overlay{position:fixed;inset:0;z-index:9999;display:none;align-items:center;justify-content:center;
  background:rgba(30,90,200,.12);border:4px dashed #2a6cf0;pointer-events:none;font:600 26px sans-serif;color:#1a4fb4}
body.sc-dragging #drop_overlay{display:flex}
"""

THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="sky", neutral_hue="slate", radius_size="lg",
                       font=["Segoe UI", "system-ui", "sans-serif"])   # local fonts only (no internet)

with gr.Blocks(title="Concrete Crack AI") as demo:
    gr.HTML(HERO)
    warn = disk_warning()
    gr.Markdown(warn, visible=bool(warn), elem_classes="diskwarn")
    gr.HTML(f"<div class='hint' style='margin:6px 4px'>💻 <b>{html_escape(PLAN['summary'])}</b></div>")
    last_report = gr.State("")

    with gr.Tabs(elem_id="maintabs") as tabs:
        # ------------------------------------------------------------------ Upload & Analyse
        with gr.Tab("📤 Upload & Analyse", id="upload"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=2, min_width=340, elem_classes="card"):
                    gr.HTML("<div class='sec-title'><span class='num'>1</span> Add a photo or video</div>")
                    # file_types=None: every file is accepted here; check_upload() then reads the content and
                    # gives a simple message if it is not a picture/video.
                    up = gr.File(label="Drop a photo or video anywhere on this page — or click here",
                                 file_types=None, type="filepath", height=170, elem_id="upload_box")
                    drop_in = gr.File(file_types=None, type="filepath", elem_id="drop_in", show_label=False)
                    with gr.Row(equal_height=True, elem_classes="linkrow"):
                        link_box = gr.Textbox(placeholder="🔗 …or paste a picture / video link (https://…)",
                                              show_label=False, lines=1, max_lines=1, scale=5, elem_id="link_box")
                        link_go = gr.Button("Load link", scale=1, min_width=96, elem_id="link_go")
                    up_msg = gr.Markdown(
                        "<span class='hint'>📷 Any photo (JPG, PNG, WebP, HEIC, TIFF, AVIF, GIF …) · 🎬 video "
                        f"(MP4, MOV, AVI, MKV, WebM …, max {CONFIG['max_video_seconds'] // 60} min) · "
                        "🌐 drag a picture from another website · 📋 <b>Ctrl+V</b> to paste a copied picture</span>",
                        elem_id="up_msg")
                    prev_img = gr.Image(label="Preview", visible=False, height=300, interactive=False)
                    prev_vid = gr.Video(label="Preview", visible=False, height=300, interactive=False)
                    fps = gr.Slider(0.5, CONFIG["video_max_fps"], value=CONFIG["video_default_fps"], step=0.5,
                                    label="Video: frames to check per second (more = slower but more thorough)",
                                    visible=False)
                    go = gr.Button("🔍 Analyse", variant="primary", interactive=False, size="lg", elem_id="go_btn")
                    gr.HTML(f"<div class='hint'>⏱️ {TIME_HINT} "
                            "Everything runs on this laptop — nothing is uploaded to the internet.</div>")
                with gr.Column(scale=3, elem_classes="card"):
                    gr.HTML("<div class='sec-title'><span class='num'>2</span> Results</div>")
                    status = gr.Markdown(elem_id="status_msg")
                    summary = gr.HTML(EMPTY_RESULTS)
                    with gr.Column(visible=False) as results_col:
                        with gr.Tabs(elem_classes="restabs"):
                            with gr.Tab("📏 Measurements"):
                                measure_box = gr.HTML()
                            with gr.Tab("🖼️ Pictures"):
                                gallery = gr.Gallery(label="Cracks (red), density, crack-only depth, zoomed views, cross-section, original — click to enlarge",
                                                     columns=3, height=360, object_fit="contain")
                                out_vid = gr.Video(label="Video with crack overlays (sampled frames)", visible=False)
                            with gr.Tab("📋 Crack table"):
                                table = gr.Dataframe(value=pd.DataFrame(columns=TABLE_COLS), wrap=True,
                                                     interactive=False, show_label=False)
                                gr.HTML("<div class='hint'>≈ mm = estimate from the depth step (±30 %). Camera-distance diff. = crack vs the surface right next to it (Depth Pro; NOT crack depth inside the material). "
                                        "px = measured on the picture.</div>")
                            with gr.Tab("📄 Full report"):
                                rep_view = gr.HTML(report_iframe(None))
                        downloads = gr.File(label="⬇️ Download the report (HTML / PDF / video)",
                                            file_count="multiple", interactive=False)

        # ------------------------------------------------------------------ Review & Verify
        with gr.Tab("✅ Review & Verify", id="review"):
            gr.HTML("<div class='tabintro'>A qualified person checks the AI report here and <b>approves</b>, "
                    "<b>rejects</b> or asks for <b>re-inspection</b>. Only approved reports become VERIFIED.</div>")
            with gr.Row(elem_classes="card"):
                rv_pick = gr.Dropdown(choices=report_choices([STATUS_PENDING]), label="Choose a report (pending first)",
                                      scale=4)
                rv_refresh = gr.Button("↻ Refresh list", scale=1)
            rv_info = gr.Markdown()
            with gr.Row(equal_height=False):
                with gr.Column(scale=3, elem_classes="card"):
                    rv_view = gr.HTML(report_iframe(None))
                with gr.Column(scale=2, min_width=360, elem_classes="card"):
                    gr.Markdown("### 👤 Reviewer")
                    with gr.Row():
                        rv_name = gr.Textbox(label="Name (required)")
                        rv_role = gr.Textbox(label="Role (required)", placeholder="e.g. structural engineer, inspector")
                    gr.Markdown("### Is each section correct?")
                    rv_ratings = [gr.Radio(RATINGS, label=s) for s in SECTIONS]
                    gr.Markdown("### Edit the AI text (your version is saved; the AI original is kept)")
                    rv_desc = gr.Textbox(label="Crack description", lines=6)
                    rv_causes = gr.Textbox(label="Likely causes", lines=6)
                    rv_repair = gr.Textbox(label="Repair guidance", lines=8)
                    gr.Markdown("### 🚩 Triage flags (tick what YOU see — they can only raise the severity)")
                    rv_flags = gr.CheckboxGroup(
                        list(TRIAGE_FLAGS), label="Seen on the concrete",
                        info="Minimum level: spalling / rust stains → Medium; exposed reinforcement / displacement "
                             "→ High; crushing / immediate hazard → Critical.")
                    rv_sev = gr.Dropdown(LEVELS, label="FINAL severity (your decision)")
                    rv_comments = gr.Textbox(label="Comments", lines=3)
                    with gr.Row():
                        b_ok = gr.Button("✔ APPROVE", variant="primary")
                        b_no = gr.Button("✖ REJECT", variant="stop")
                        b_re = gr.Button("↻ NEEDS RE-INSPECTION")
                    rv_msg = gr.Markdown()
                    rv_files = gr.File(label="Download report", file_count="multiple", interactive=False)

        # ------------------------------------------------------------------ History
        with gr.Tab("🗂️ History", id="history"):
            gr.HTML("<div class='tabintro'>All saved reports. Click a row, then <b>Open</b> to see it or "
                    "<b>Review</b> to check it.</div>")
            with gr.Row(elem_classes="card"):
                h_search = gr.Textbox(label="Search (report ID, file name, reviewer)", scale=3)
                h_status = gr.Dropdown(["All"] + ALL_STATUSES, value="All", label="Status", scale=2)
                h_sev = gr.Dropdown(["All"] + LEVELS, value="All", label="Severity", scale=1)
                h_from = gr.Textbox(label="From date (YYYY-MM-DD)", scale=1)
                h_to = gr.Textbox(label="To date (YYYY-MM-DD)", scale=1)
                h_go = gr.Button("Search", variant="primary", scale=1)
            h_count = gr.Markdown()
            h_table = gr.Dataframe(interactive=False, wrap=True, max_height=380)
            with gr.Row():
                h_pick = gr.Dropdown(label="Report (click a row above or choose here)", scale=4)
                h_open = gr.Button("📄 Open", scale=1)
                h_review = gr.Button("✍ Review / re-review", scale=1)
            h_files = gr.File(label="Download", file_count="multiple", interactive=False)
            h_view = gr.HTML(report_iframe(None))

        # ------------------------------------------------------------------ Dashboard
        with gr.Tab("📊 Dashboard", id="dashboard"):
            d_refresh = gr.Button("↻ Refresh", size="sm")
            d_html = gr.HTML()

        # ------------------------------------------------------------------ About
        with gr.Tab("ℹ️ About", id="about"):
            gr.Markdown(about_md())

    # ---- events
    up.change(on_upload, up, [prev_img, prev_vid, up_msg, fps, go], api_name="check_upload")
    drop_in.change(on_drop_file, drop_in, [up, drop_in], show_progress="hidden")
    link_go.click(on_link, link_box, [up, up_msg, link_box], api_name="load_link")
    link_box.submit(on_link, link_box, [up, up_msg, link_box])
    go.click(run_analysis, [up, fps], [status, summary, gallery, table, out_vid, rep_view, downloads, rv_pick,
                                       last_report, measure_box, results_col], concurrency_limit=1,
             api_name="analyse")

    rv_outputs = [rv_view, rv_desc, rv_causes, rv_repair, rv_sev, rv_comments, *rv_ratings, rv_files, rv_info,
                  rv_flags]
    rv_pick.change(load_for_review, rv_pick, rv_outputs, api_name="load_review")
    rv_refresh.click(lambda v: gr.update(choices=report_choices([STATUS_PENDING]), value=v), rv_pick, rv_pick,
                     api_name="refresh_review_list")
    rv_inputs = [rv_pick, rv_name, rv_role, rv_desc, rv_causes, rv_repair, rv_sev, rv_comments, *rv_ratings,
                 rv_flags]
    for btn, dec, api in [(b_ok, "APPROVE", "approve"), (b_no, "REJECT", "reject"),
                          (b_re, "NEEDS RE-INSPECTION", "reinspect")]:
        btn.click(lambda *a, d=dec: submit_review(d, *a), rv_inputs, [rv_msg, rv_view, rv_files, rv_pick],
                  api_name=api)

    h_inputs = [h_search, h_status, h_sev, h_from, h_to]
    h_go.click(history_table, h_inputs, [h_table, h_pick, h_count], api_name="history")
    h_table.select(history_select, h_table, h_pick)
    h_open.click(history_open, h_pick, [h_view, h_files], api_name="open_report")
    h_review.click(to_review, h_pick, [tabs, rv_pick])

    d_refresh.click(dashboard, None, d_html, api_name="dashboard")
    demo.load(dashboard, None, d_html)
    demo.load(history_table, h_inputs, [h_table, h_pick, h_count])


if __name__ == "__main__":
    print(f"Data folder: {DATA}")
    if warn:
        print(warn.replace("*", ""))
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=int(os.environ.get("CRACK_AI_PORT") or CONFIG["server_port"]),
        inbrowser=CONFIG["open_browser"] and not (os.environ.get("CRACK_AI_NO_BROWSER") or os.environ.get("STEEL_CRACK_NO_BROWSER")),
        allowed_paths=[str(DATA)], max_file_size=f"{CONFIG['max_upload_mb']}mb",
        theme=THEME, css=CSS, footer_links=[], head=FORCE_LIGHT + DROP_JS)
