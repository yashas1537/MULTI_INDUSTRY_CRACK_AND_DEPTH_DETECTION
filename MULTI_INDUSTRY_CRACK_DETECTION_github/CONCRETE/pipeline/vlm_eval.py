r"""VLM test (no app change): does the AI's own severity opinion agree with the rule-based severity?
Same file in the STEEL and CONCRETE projects.

Reference = this project's rule-based severity (app\severity.py + severity_rules.json) computed from the TRUE crack
mask of each picture (ground truth), on a 3-step scale: Low / Medium / High (High and Critical together).
Pictures: Validation and Test sets of this project (multiscale_eval.sets_for_project), stratified: up to N pictures
per reference level, fixed random seed. The VLM sees the photo, the YOLO overlay and the YOLO numbers (app model and
confidence), exactly like the app.
Candidates: model 2B / 4B x prompt "current" / "new" (clear level guide, "use the whole scale").
Chosen on Validation (exact agreement, then within-one), measured on Test.

Run:  .\.venv\Scripts\python.exe pipeline\vlm_eval.py --models 2B,4B [--n 8] [--qwen4b <folder>]
Writes results\vlm_eval\vlm_eval.md / .json (+ every answer).
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, describe_crack, free_gpu, load_yolo, overlay_image, yolo_on_image  # noqa: E402
from multiscale_eval import load, sets_for_project  # noqa: E402

sys.path.insert(0, str(ROOT / "app"))
from severity import classify, crack_metrics, load_rules  # noqa: E402

OUT = ROOT / "results/vlm_eval"
LEVELS3 = {"Low": "Low", "Medium": "Medium", "High": "High", "Critical": "High"}
NEW_SEVERITY = """5. Severity - choose exactly ONE of Low, Medium or High. Use the whole scale; do not choose Medium unless it
   really fits:
   - Low: one or a few short, thin (hairline) cracks covering a small part of the picture.
   - Medium: several cracks, or one long crack, or a crack that is clearly wide.
   - High: long AND wide cracks, branched or network cracks, many cracks, or cracks over a large part of the picture.
   Write this line exactly as "Severity: <Low|Medium|High> - <short reason>". This is an AI screening opinion only.
"""


def severity_of(text):
    for line in text.splitlines():
        if "severity" in line.lower():
            m = re.search(r"\b(low|medium|moderate|high|severe|critical)\b", line, re.I)
            if m:
                w = m.group(1).lower()
                return {"moderate": "Medium", "severe": "High", "critical": "High"}.get(w, w.capitalize())
    return "Not stated"


def gt_info(gt, w, h):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), 8)
    cracks, mask = [], np.zeros_like(gt)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 10:
            continue
        m = lab == i
        mask |= m
        x, y, bw, bh = stats[i, :4]
        cracks.append(describe_crack(m, (x, y, x + bw, y + bh), 1.0, w, h))
    return mask, {"width": w, "height": h, "crack_count": len(cracks), "crack_pixels": int(mask.sum()),
                  "crack_area_percent": round(100 * mask.sum() / (w * h), 3), "cracks": cracks}


def pick(items, n, seed, rules):
    rng = random.Random(seed)
    items = [it for it in items if it[1] is not None]
    rng.shuffle(items)
    out, cnt = [], {"Low": 0, "Medium": 0, "High": 0}
    for ip, gp in items:
        if all(v >= n for v in cnt.values()):
            break
        img, gt = load(ip, gp)
        mask, info = gt_info(gt, img.shape[1], img.shape[0])
        if info["crack_count"] == 0:
            continue
        lv = LEVELS3[classify(crack_metrics(mask, info), rules)["level"]]
        if cnt[lv] < n:
            cnt[lv] += 1
            out.append((ip, gp, lv))
    return out, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="2B,4B")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--qwen4b", default=str(Path(__file__).resolve().parents[2] / "STEEL/models/Qwen3-VL-4B-Instruct-sharded"))
    a = ap.parse_args()
    import vlm_module
    cfg = json.loads((ROOT / "app/config.json").read_text(encoding="utf-8"))
    conf, rules = float(cfg["yolo_confidence"]), load_rules()
    val, test = sets_for_project()
    pool = {"val": [x for v in val.values() for x in v], "test": [x for v in test.values() for x in v]}
    chosen = {s: pick(pool[s], a.n, 2026, rules) for s in pool}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "tmp"
    tmp.mkdir(exist_ok=True)
    yolo = load_yolo(ROOT / cfg["yolo_checkpoint"])
    jobs = []
    for split, (lst, cnt) in chosen.items():
        print(split, "pictures per reference level:", cnt, flush=True)
        for i, (ip, gp, lv) in enumerate(lst):
            img, _ = load(ip, gp)
            mask, info = yolo_on_image(yolo, img, conf)
            if info["crack_count"] == 0:
                jobs.append({"split": split, "image": str(ip), "ref": lv, "yolo_cracks": 0})
                continue
            o, p = tmp / f"{split}_{i}_o.png", tmp / f"{split}_{i}_p.png"
            cv2.imwrite(str(o), img)
            cv2.imwrite(str(p), overlay_image(img, mask))
            jobs.append({"split": split, "image": str(ip), "ref": lv, "yolo_cracks": info["crack_count"],
                         "o": str(o), "p": str(p), "info": info})
    del yolo
    free_gpu()
    answers = {}
    for mname in a.models.split(","):
        if mname == "4B":
            if not (Path(a.qwen4b) / "model.safetensors.index.json").exists():
                print("4B model not found:", a.qwen4b); continue
            vlm_module.MODEL_PATH = a.qwen4b
        vlm = vlm_module.QwenVL()
        print(mname, "loaded in", vlm.load_seconds, "s", flush=True)
        for pname in ("current", "new"):
            key = f"{mname}|{pname}"
            answers[key] = []
            t0 = time.time()
            for j in jobs:
                if not j["yolo_cracks"]:
                    answers[key].append("Not asked (YOLO found no crack)"); continue
                prompt = vlm_module.build_crack_prompt(j["info"])
                if pname == "new":
                    prompt = re.sub(r"5\. Severity.*?(?=6\. )", NEW_SEVERITY, prompt, flags=re.S)
                from PIL import Image
                ims = []
                for pth in (j["o"], j["p"]):
                    im = Image.open(pth).convert("RGB")
                    s = (vlm_module.MAX_PIXELS / (im.width * im.height)) ** 0.5
                    if s < 1:
                        im = im.resize((max(32, int(im.width * s)), max(32, int(im.height * s))), Image.LANCZOS)
                    ims.append(im)
                answers[key].append(vlm.ask(prompt, ims, max_new_tokens=500))
            print(key, f"{(time.time() - t0) / max(1, len(jobs)):.1f} s per picture, GPU peak {vlm.peak_gb()} GB", flush=True)
            answers[key + "|secs"] = round((time.time() - t0) / max(1, len(jobs)), 1)
            answers[key + "|gpu"] = vlm.peak_gb()
        vlm.close()
        del vlm
        free_gpu()
    order = ["Low", "Medium", "High"]

    def stats(key, split):
        rows = [(j["ref"], severity_of(ans)) for j, ans in zip(jobs, answers[key]) if j["split"] == split and j["yolo_cracks"]]
        n = len(rows)
        ok = sum(r == p for r, p in rows)
        near = sum(p in order and abs(order.index(r) - order.index(p)) <= 1 for r, p in rows)
        dist = {lv: sum(p == lv for _, p in rows) for lv in order + ["Not stated"]}
        return {"pictures": n, "exact": round(ok / max(n, 1), 3), "within_one": round(near / max(n, 1), 3),
                "answers": dist, "medium_share": round(dist["Medium"] / max(n, 1), 3)}

    keys = [k for k in answers if "|" in k and not k.endswith(("|secs", "|gpu"))]
    res = {"model": cfg["yolo_checkpoint"], "conf": conf, "n_per_level": a.n,
           "levels": {s: chosen[s][1] for s in chosen}, "candidates": {}}
    for k in keys:
        res["candidates"][k] = {"val": stats(k, "val"), "test": stats(k, "test"),
                                "seconds_per_picture": answers[k + "|secs"], "gpu_peak_gb": answers[k + "|gpu"]}
    best = max(keys, key=lambda k: (res["candidates"][k]["val"]["exact"], res["candidates"][k]["val"]["within_one"],
                                    -res["candidates"][k]["seconds_per_picture"]))
    res["chosen_on_val"] = best
    (OUT / "vlm_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / "vlm_answers.json").write_text(json.dumps({"jobs": [{k: v for k, v in j.items() if k != "info"} for j in jobs],
                                                     "answers": {k: v for k, v in answers.items() if k in keys}}, indent=1),
                                          encoding="utf-8")
    L = [f"# VLM severity test - {ROOT.name}", "",
         "Reference = rule-based severity from the TRUE crack mask (Low / Medium / High; Critical counted as High).",
         f"Pictures per level: val {res['levels']['val']}, test {res['levels']['test']}. Chosen on Validation: **{best}**.", "",
         "| Model / prompt | Val exact | Val within one | Test exact | Test within one | Test answers L/M/H/none | s per picture | GPU GB |",
         "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        c = res["candidates"][k]
        d = c["test"]["answers"]
        L.append(f"| {k} | {c['val']['exact']} | {c['val']['within_one']} | **{c['test']['exact']}** | {c['test']['within_one']} | "
                 f"{d['Low']}/{d['Medium']}/{d['High']}/{d['Not stated']} | {c['seconds_per_picture']} | {c['gpu_peak_gb']} |")
    (OUT / "vlm_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
