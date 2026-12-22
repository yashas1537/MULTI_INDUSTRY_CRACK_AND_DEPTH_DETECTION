r"""End-to-end test of the running SOLAR web app (start it first, port 7880). Inputs: app\make_test_inputs.py
(real solar Test pictures). Uses the same actions as the browser.

Run:  .venv\Scripts\python.exe app\test_app_flow.py
Writes results\app_tests\test_results.md
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from gradio_client import Client, handle_file

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/app_tests"
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "pipeline"))
log = []
IMAGES = ["physical_damage.jpg", "defective.png", "dusty.png", "bird_drop.png", "snow.png", "no_defect_panel.png"]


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


def offline_checks():
    """Fact-check and severity rules without the app."""
    from fact_check import fact_check
    from severity import classify
    from solar_detect import boxes_to_info
    t, c = fact_check("Bird droppings reduce the power output by 25%.", "description")
    check(c and c[0]["rule"] == "NO_POWER_NUMBER_WITHOUT_SOURCE", f"fact-check: invented power-loss % replaced -> {t[:70]}")
    t, c = fact_check("Soiling can reduce yield by 3-5% per year [2].", "causes")
    check(not c, "fact-check: a power-loss % WITH a cited source is kept")
    t, c = fact_check("The crack in the glass is about 2 mm deep.", "description")
    check(any(x["rule"] == "PHOTO_NO_CRACK_DEPTH" for x in c), "fact-check: crack depth from a photo replaced")
    t, c = fact_check("1. Remove the broken module from the roof.", "repair")
    check(any(x["rule"] == "ELECTRICAL_SAFETY" for x in c), "fact-check: electrical-safety note added to handling a broken module")
    _, i = boxes_to_info([("Dusty", 0.9, 0, 0, 100, 100)], 640, 640, 0.25)
    _, j = boxes_to_info([("Physical Damage", 0.9, 0, 0, 100, 100)], 640, 640, 0.25)
    _, k = boxes_to_info([("Non Defective", 0.9, 0, 0, 600, 600)], 640, 640, 0.25)
    check(classify(i)["level"] in ("Low", "Medium") and classify(j)["level"] in ("High", "Critical")
          and classify(k)["level"] == "None",
          f"severity rules: small dust -> {classify(i)['level']}, physical damage -> {classify(j)['level']}, "
          f"only healthy panel -> {classify(k)['level']}")


def main():
    c = Client(f"http://127.0.0.1:{os.environ.get('CRACK_AI_PORT') or 7880}/", verbose=False)
    bad, long_vid = make_bad_files()

    say("## 0. Rules (offline)")
    offline_checks()

    say("\n## 1. Upload checks")
    try:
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
    ids, secs = {}, {}
    for name in IMAGES + ["test_video_18s.mp4"]:
        t = time.time()
        res = c.predict(handle_file(str(T / name)), 1.0, api_name="/analyse")
        m = re.search(r"SOL-\d{8}-\d{6}-[0-9A-F]{4}", str(res[0]))
        rid = m.group(0) if m else None
        ids[name], secs[name] = rid, round(time.time() - t)
        ok = bool(rid) and ("Analysis finished" in res[0] or "No defect detected" in res[0])
        check(ok, f"{name}: {secs[name]} s -> {rid} | {res[0][:100]}")
    from storage import get_report
    r = get_report(ids["no_defect_panel.png"])
    check(r["ai"]["overall"]["no_defect"] and r["crack_count"] == 0 and r["rule_severity"] == "None",
          "healthy-panel picture -> 'no defect' report saved (severity None)")
    pd_rep = get_report(ids["physical_damage.jpg"])
    check("Physical Damage" in pd_rep["ai"]["overall"]["classes"] and pd_rep["rule_severity"] in ("High", "Critical"),
          f"physical damage found -> rule severity {pd_rep['rule_severity']} "
          f"({pd_rep['ai']['overall']['classes']})")
    for name in ("dusty.png", "bird_drop.png", "snow.png", "defective.png"):
        rr = get_report(ids[name])
        say(f"INFO  {name}: found {rr['ai']['overall']['classes'] or 'nothing'} -> rule severity {rr['rule_severity']}, "
            f"AI opinion {rr['ai_severity']}")
    v = get_report(ids["test_video_18s.mp4"])["ai"]
    check(len(v["video"]["frames"]) == 18 and len(v["items"]) <= 3,
          f"video: {len(v['video']['frames'])} frames sampled, {v['video']['frames_with_cracks']} with defects, "
          f"{len(v['items'])} top frames analysed, overlay video {v['video']['overlay_video']}")
    for name, rid in ids.items():
        rep = get_report(rid)
        f = Path(rep["folder"])
        check((f / "report.html").exists() and (f / "report.pdf").exists() and rep["status"].startswith("PENDING"),
              f"{name}: report.html + report.pdf exist, status {rep['status']}")

    say("\n## 2b. Depth inside boxes, tilt, AI texts")
    import solar_depth
    it = pd_rep["ai"]["items"][0]
    dp = it.get("depth") or {}
    boxes_txt = "; ".join("#%s %s %s m" % (b["n"], b["class"], b["median_distance_m"]) for b in dp.get("boxes", []))
    check(bool(dp.get("png")) and (Path(pd_rep["folder"]) / dp["png"]).exists()
          and len(dp.get("boxes", [])) == it["yolo"]["defect_count"],
          f"physical_damage: depth-in-boxes picture + distance for every box ({boxes_txt})")
    say(f"INFO  physical_damage: tilt -> {solar_depth.tilt_text(dp.get('tilt'))}")
    h = (Path(pd_rep["folder"]) / "report.html").read_text(encoding="utf-8")
    check(solar_depth.WARNING in h and "Is depth useful for this type?" in h, "report shows depth table + depth warning")
    nd = get_report(ids["no_defect_panel.png"])["ai"]["items"][0].get("depth") or {}
    check(nd.get("text") == solar_depth.NO_DEFECT, "healthy panel: 'no defect box - depth not used'")
    check(bool(it.get("description")) and bool(pd_rep["ai"].get("causes", {}).get("text"))
          and bool(pd_rep["ai"].get("repair", {}).get("text")) and pd_rep["ai"]["causes"].get("hits"),
          f"AI description + causes + maintenance guidance with {len(pd_rep['ai']['causes']['hits'])} cited solar passages")
    srcs = {x["source"] for x in pd_rep["ai"]["causes"]["hits"] + pd_rep["ai"]["repair"]["hits"]}
    check(all(("IEA" in s or "Wikipedia" in s) for s in srcs), f"RAG used only SOLAR documents: {sorted(srcs)}")

    say("\n## 3. Human verification")
    A = ids["physical_damage.jpg"]
    load = c.predict(A, api_name="/load_review")
    desc = load[1] + "\n\nReviewer note: the shattered area is larger than the box."
    ratings = ["Correct", "Correct", "Correct", "Partly correct", "Partly correct", "Correct"]
    m = c.predict(A, "", "", desc, load[2], load[3], "High", "", *ratings, [], api_name="/approve")
    check("required" in m[0], "approve without name/role is refused")
    m = c.predict(A, "Test Reviewer", "PV technician", desc, load[2], load[3], "High",
                  "Box smaller than the damage.", *ratings, [], api_name="/approve")
    check("VERIFIED" in m[0], f"approve with edits: {m[0][:90]}")
    B = ids["dusty.png"]
    load = c.predict(B, api_name="/load_review")
    m = c.predict(B, "Test Reviewer", "O&M engineer", load[1], load[2], load[3], "Low",
                  "Causes text not convincing.", *[None] * 6, [], api_name="/reject")
    check("REJECTED" in m[0], f"reject: {m[0][:80]}")
    m = c.predict(B, "Second Reviewer", "Senior O&M engineer", load[1], load[2], load[3], "Low",
                  "Re-reviewed after rejection - acceptable as screening.", *["Correct"] * 6, [], api_name="/approve")
    check("VERIFIED" in m[0], "rejected report re-reviewed and approved")
    V = ids["test_video_18s.mp4"]
    load = c.predict(V, api_name="/load_review")
    m = c.predict(V, "Test Reviewer", "PV technician", load[1], load[2], load[3], "Medium",
                  "Please re-film closer to the panels.", *[None] * 6, [], api_name="/reinspect")
    check("RE-INSPECTION" in m[0], f"needs re-inspection: {m[0][:80]}")
    S = ids["snow.png"]
    load = c.predict(S, api_name="/load_review")
    m = c.predict(S, "Test Reviewer", "PV technician", load[1], load[2], load[3], "Low",
                  "Glass broken under the snow.", *["Correct"] * 6, ["Broken or shattered glass"], api_name="/approve")
    r2 = get_report(S)
    check("raised from **Low** to **High**" in m[0] and r2["final_severity"] == "High"
          and r2["human"]["triage_flags"] == ["Broken or shattered glass"],
          f"triage flag raises Low -> High: {r2['final_severity']}")
    m = c.predict(S, "Test Reviewer", "PV technician", load[1], load[2], load[3], "Critical", "", *["Correct"] * 6,
                  ["Frame bent / panel loose"], api_name="/approve")
    check(get_report(S)["final_severity"] == "Critical" and "raised" not in m[0],
          "triage flag never lowers the severity (Critical stays Critical)")
    check("Reviewer triage flags" in (Path(r2["folder"]) / "report.html").read_text(encoding="utf-8"),
          "triage flags shown in the HTML report")
    rep = get_report(A)
    check(rep["human"]["description"] != rep["ai"]["items"][0]["description"] and "Reviewer note" in rep["human"]["description"],
          "AI original and human-edited description are both stored")
    from storage import get_reviews
    check(len(get_reviews(B)) == 2, "both reviews of the re-reviewed report are kept")
    from pypdf import PdfReader
    pdf = Path(rep["folder"]) / "report.pdf"
    txt = " ".join(p.extract_text() or "" for p in PdfReader(str(pdf)).pages[:2])
    check("VERIFIED" in txt and "Test Reviewer" in txt and "Solar Panel" in txt,
          f"PDF shows Solar report + VERIFIED + reviewer name ({pdf.stat().st_size // 1024} KB)")

    say("\n## 4. History and dashboard")
    h = c.predict("", "All", "All", "", "", api_name="/history")
    check("report(s) found" in h[2], f"history: {h[2]}")
    h = c.predict("", "VERIFIED", "All", "", "", api_name="/history")
    check(int(h[2].split()[0]) >= 3, f"filter status=VERIFIED: {h[2]}")
    h = c.predict("bird_drop", "All", "All", "", "", api_name="/history")
    check(int(h[2].split()[0]) >= 1, f"search 'bird_drop': {h[2]}")
    o = c.predict(ids["bird_drop.png"], api_name="/open_report")
    check("iframe" in o[0] and o[1], "re-open a report from history (viewer + downloads)")
    d = c.predict(api_name="/dashboard")
    check("total inspections" in d and "Verified" in d and "total defects" in d, "dashboard renders")

    (T / "test_report_ids.json").write_text(json.dumps({"ids": ids, "seconds": secs}, indent=2))
    n_fail = sum(1 for l in log if l.startswith("FAIL"))
    say(f"\n**{sum(1 for l in log if l.startswith('PASS'))} passed, {n_fail} failed**")
    (T / "test_results.md").write_text("# Solar web app end-to-end test\n\n" + "\n".join(
        f"- {l}" if l.startswith(("PASS", "FAIL", "INFO")) else l for l in log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
