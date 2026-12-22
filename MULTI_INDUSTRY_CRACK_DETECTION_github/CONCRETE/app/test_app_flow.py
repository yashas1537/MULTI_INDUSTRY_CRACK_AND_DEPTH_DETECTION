r"""End-to-end test of the running CONCRETE web app (start it first, port 7870). Inputs: app\make_test_inputs.py
(real concrete Test photos). Uses the same actions as the browser.

Run:  .\.venv\Scripts\python.exe app\test_app_flow.py
Writes results\app_tests\test_results.md
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from gradio_client import Client, handle_file

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/app_tests"
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "pipeline"))
log = []


def say(msg):
    print(msg, flush=True)
    log.append(msg)


def check(cond, what):
    say(("PASS  " if cond else "FAIL  ") + what)
    return cond


def make_bad_files():
    (T / "not_an_image.txt").write_text("hello", encoding="utf-8")
    long_vid = T / "too_long_130s.mp4"
    if not long_vid.exists():
        w = imageio_ffmpeg.write_frames(str(long_vid), (64, 48), fps=1, codec="libx264", pix_fmt_in="rgb24",
                                        pix_fmt_out="yuv420p", macro_block_size=2)
        w.send(None)
        for _ in range(130):
            w.send(np.zeros((48, 64, 3), np.uint8).tobytes())
        w.close()
    return T / "not_an_image.txt", long_vid


def depth_view_checks(get_report, ids, crack_name, none_name, video_name):
    """Crack-only depth view (app/depth_view.py): pictures, per-crack numbers, warning, no-crack picture."""
    import depth_view
    rep = get_report(ids[crack_name])
    f = Path(rep["folder"])
    it = rep["ai"]["items"][0]
    dv = it.get("depth_view") or {}
    pics = [dv.get("crack_only_png"), dv.get("profile_png")]
    check(all(p and (f / p).exists() for p in pics),
          f"{crack_name}: crack-only depth image + cross-section graph saved "
          f"(zoom runs {dv.get('zoom_runs')}, zoom panel {'yes' if dv.get('zoom_png') else 'no - full photo used'})")
    rows = dv.get("cracks", [])
    check(len(rows) == it["yolo"]["crack_count"] and all("meaning" in r for r in rows),
          f"{crack_name}: camera-distance difference for every crack: "
          + "; ".join(f"#{r['n']} {depth_view.table_text(r)}" for r in rows))
    h = (f / "report.html").read_text(encoding="utf-8")
    check(depth_view.WARNING in h and "Camera-distance diff. (mm)" in h and "Relative depth per crack" in h,
          f"{crack_name}: report shows crack-only depth, per-crack table and the depth warning")
    nrep = get_report(ids[none_name])
    ndv = nrep["ai"]["items"][0].get("depth_view") or {}
    check(ndv.get("text") == depth_view.NO_CRACK and (Path(nrep["folder"]) / ndv.get("none_png", "x")).exists()
          and depth_view.NO_CRACK in (Path(nrep["folder"]) / "report.html").read_text(encoding="utf-8"),
          f"{none_name}: '{depth_view.NO_CRACK}' picture + text in the report")
    v = get_report(ids[video_name])["ai"]
    check(all((it.get("depth_view") or {}).get("crack_only_png") for it in v["items"] if it["yolo"]["crack_count"]),
          f"{video_name}: crack-only depth image for each analysed frame")


def main():
    c = Client(f"http://127.0.0.1:{os.environ.get('CRACK_AI_PORT') or 7870}/", verbose=False)
    bad, long_vid = make_bad_files()

    say("## 1. Upload checks")
    try:   # Gradio itself blocks wrong types before our code (toast message in the browser)
        out = c.predict(handle_file(str(bad)), api_name="/check_upload")
        msg = str(out[2])
    except Exception as e:  # noqa: BLE001
        msg = str(e)
    check("not supported" in msg or "Invalid file type" in msg, f"wrong file type rejected: {msg[:110]}")
    out = c.predict(handle_file(str(long_vid)), api_name="/check_upload")
    check("limit is 120" in str(out[2]), f"too-long video rejected: {out[2][:110]}")
    out = c.predict(handle_file(str(T / "test_video_18s.mp4")), api_name="/check_upload")
    check("Video ready" in str(out[2]), f"18 s video accepted: {out[2][:80]}")

    say("\n## 2. Analyses")
    ids = {}
    cases = [(n, T / n) for n in ("crack_rissbilder.png", "crack_volker.jpg", "crack_rissbilder_2.png",
                                  "no_crack_wall.png", "test_video_18s.mp4")]
    for name, path in cases:
        t = time.time()
        res = c.predict(handle_file(str(path)), 1.0, api_name="/analyse")
        m = re.search(r"SCR-\d{8}-\d{6}-[0-9A-F]{4}", str(res[0]))   # State outputs are not returned by the client
        rid = m.group(0) if m else None
        ids[name] = rid
        ok = bool(rid) and ("Analysis finished" in res[0] or "No crack detected" in res[0])
        check(ok, f"{name}: {time.time() - t:.0f} s -> {rid} | {res[0][:100]}")
    from storage import get_report
    r = get_report(ids["no_crack_wall.png"])
    check(r["ai"]["overall"]["no_crack"] and r["crack_count"] == 0, "crack-free image -> 'no crack' report saved")
    v = get_report(ids["test_video_18s.mp4"])["ai"]
    check(len(v["video"]["frames"]) == 18 and len(v["items"]) <= 3,
          f"video: {len(v['video']['frames'])} frames sampled, {v['video']['frames_with_cracks']} with cracks, "
          f"{len(v['items'])} top frames analysed, overlay video {v['video']['overlay_video']}")
    for name, rid in ids.items():
        rep = get_report(rid)
        f = Path(rep["folder"])
        check((f / "report.html").exists() and (f / "report.pdf").exists() and rep["status"].startswith("PENDING"),
              f"{name}: report.html + report.pdf exist, status {rep['status']}, rule severity "
              f"{rep['rule_severity']}, AI opinion {rep['ai_severity']}")
    depth_view_checks(get_report, ids, "crack_rissbilder.png", "no_crack_wall.png", "test_video_18s.mp4")

    say("\n## 3. Human verification")
    load = c.predict(ids["crack_rissbilder.png"], api_name="/load_review")
    desc = load[1] + "\n\nReviewer note: one thin branch of the crack was not marked."
    ratings = ["Correct", "Correct", "Partly correct", "Partly correct", "Partly correct", "Correct"]
    m = c.predict(ids["crack_rissbilder.png"], "", "", desc, load[2], load[3], "Medium", "", *ratings, [], api_name="/approve")
    check("required" in m[0], "approve without name/role is refused")
    m = c.predict(ids["crack_rissbilder.png"], "Test Reviewer", "NDT inspector", desc, load[2], load[3], "Medium",
                  "YOLO missed part of the crack.", *ratings, [], api_name="/approve")
    check("VERIFIED" in m[0], f"approve with edits: {m[0][:90]}")

    load = c.predict(ids["crack_volker.jpg"], api_name="/load_review")
    m = c.predict(ids["crack_volker.jpg"], "Test Reviewer", "Engineer", load[1], load[2], load[3], "Low",
                  "Causes text not convincing.", *[None] * 6, [], api_name="/reject")
    check("REJECTED" in m[0], f"reject: {m[0][:80]}")
    m = c.predict(ids["crack_volker.jpg"], "Second Reviewer", "Senior engineer", load[1], load[2], load[3], "Low",
                  "Re-reviewed after rejection - acceptable as screening.", *["Correct"] * 6, [], api_name="/approve")
    check("VERIFIED" in m[0], "rejected report re-reviewed and approved")
    load = c.predict(ids["test_video_18s.mp4"], api_name="/load_review")
    m = c.predict(ids["test_video_18s.mp4"], "Test Reviewer", "NDT inspector", load[1], load[2], load[3], "High",
                  "Please re-film with a ruler for scale.", *[None] * 6, [], api_name="/reinspect")
    check("RE-INSPECTION" in m[0], f"needs re-inspection: {m[0][:80]}")
    # triage flags can only RAISE the severity
    load = c.predict(ids["crack_rissbilder_2.png"], api_name="/load_review")
    m = c.predict(ids["crack_rissbilder_2.png"], "Test Reviewer", "Structural engineer", load[1], load[2], load[3],
                  "Low", "Rebar visible at the crack.", *["Correct"] * 6,
                  ["Exposed reinforcement (steel bars visible)"], api_name="/approve")
    r2 = get_report(ids["crack_rissbilder_2.png"])
    check("raised from **Low** to **High**" in m[0] and r2["final_severity"] == "High"
          and r2["human"]["triage_flags"] == ["Exposed reinforcement (steel bars visible)"],
          f"triage flag raises Low -> High: {r2['final_severity']}")
    m = c.predict(ids["crack_rissbilder_2.png"], "Test Reviewer", "Structural engineer", load[1], load[2], load[3],
                  "Critical", "", *["Correct"] * 6, ["Spalling (pieces of concrete broken off)"], api_name="/approve")
    check(get_report(ids["crack_rissbilder_2.png"])["final_severity"] == "Critical" and "raised" not in m[0],
          "triage flag never lowers the severity (Critical stays Critical)")
    html_txt = (Path(r2["folder"]) / "report.html").read_text(encoding="utf-8")
    check("Reviewer triage flags" in html_txt, "triage flags shown in the HTML report")
    r1 = get_report(ids["crack_rissbilder.png"])
    it = r1["ai"]["items"][0]
    check(bool(it.get("density")) and (Path(r1["folder"]) / it["density"]["png"]).exists(),
          f"crack-density heatmap saved (max {it.get('density', {}).get('max_window_pct')} % of window)")

    rep = get_report(ids["crack_rissbilder.png"])
    ai_desc = rep["ai"]["items"][0]["description"]
    check(rep["human"]["description"] != ai_desc and "Reviewer note" in rep["human"]["description"],
          "AI original and human-edited description are both stored")
    from storage import get_reviews
    check(len(get_reviews(ids["crack_volker.jpg"])) == 2, "both reviews of the re-reviewed report are kept")

    from pypdf import PdfReader
    pdf = Path(rep["folder"]) / "report.pdf"
    txt = " ".join(p.extract_text() or "" for p in PdfReader(str(pdf)).pages[:2])
    check("VERIFIED" in txt and "Test Reviewer" in txt, f"PDF shows VERIFIED + reviewer name ({pdf.stat().st_size // 1024} KB)")

    say("\n## 4. History and dashboard")
    h = c.predict("", "All", "All", "", "", api_name="/history")
    check("report(s) found" in h[2], f"history: {h[2]}")
    h = c.predict("", "VERIFIED", "All", "", "", api_name="/history")
    check(h[2].startswith("2 ") or "2 report" in h[2] or int(h[2].split()[0]) >= 2, f"filter status=VERIFIED: {h[2]}")
    h = c.predict("crack_rissbilder_2", "All", "All", "", "", api_name="/history")
    check(int(h[2].split()[0]) >= 1, f"search 'crack_rissbilder_2': {h[2]}")
    o = c.predict(ids["crack_rissbilder_2.png"], api_name="/open_report")
    check("iframe" in o[0] and o[1], "re-open a report from history (viewer + downloads)")
    d = c.predict(api_name="/dashboard")
    check("total inspections" in d and "Verified" in d, "dashboard renders")

    (T / "test_report_ids.json").write_text(json.dumps(ids, indent=2))
    n_fail = sum(1 for l in log if l.startswith("FAIL"))
    say(f"\n**{sum(1 for l in log if l.startswith('PASS'))} passed, {n_fail} failed**")
    (T / "test_results.md").write_text("# Concrete web app end-to-end test\n\n" + "\n".join(
        f"- {l}" if l.startswith(("PASS", "FAIL")) else l for l in log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
