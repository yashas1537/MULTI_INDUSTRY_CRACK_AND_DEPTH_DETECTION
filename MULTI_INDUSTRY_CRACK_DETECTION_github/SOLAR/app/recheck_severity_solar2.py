r"""Re-check the SOLAR severity rules for solar2 (Validation decides, Test only measured).

Option A = current rules (thresholds from solar1's 329 Validation pictures, ground truth).
Option B = same method (75th percentile of each class's covered area, ground truth) on the solar2 Validation list
           (650 pictures = solar1 val + new val).
The option whose model levels (solar2 @ app conf) agree more often with the ground-truth levels on VALIDATION is
kept. Test sets are only measured. Rules are written only if B wins (old file backed up before).
Uses cached predictions results\compare_solar3\preds_solar2.json (made by pipeline\compare_models.py).
Run: .venv\Scripts\python.exe app\recheck_severity_solar2.py
"""
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
from severity import LEVEL_ORDER, RULES_PATH, classify, load_rules  # noqa: E402
from solar_detect import CLASSES, boxes_to_info  # noqa: E402

D = ROOT / "models_data/yolo_solar2_clean"
OUT = ROOT / "results/compare_solar3/severity_recheck_solar2.md"


def lst(k):
    return [str(Path(p)) for p in (D / f"{k}.txt").read_text(encoding="utf-8").split()]


def main():
    conf = json.loads((APP / "config.json").read_text(encoding="utf-8"))["yolo_confidence"]
    cache = json.loads((ROOT / "results/compare_solar3/preds_solar2.json").read_text())
    size = {}

    def info(n, gt):
        if n not in size:
            h, w = cv2.imread(n).shape[:2]
            size[n] = (w, h)
        w, h = size[n]
        d = cache[n]
        boxes = [(CLASSES[g[0]], 1.0, *g[1:]) for g in d["gt"]] if gt else \
            [(CLASSES[p[0]], p[1], *p[2:]) for p in d["pred"] if p[1] >= conf]
        return boxes_to_info(boxes, w, h, conf)[1]

    def agreement(names, rules):
        lp = [classify(info(n, False), rules)["level"] for n in names]
        lg = [classify(info(n, True), rules)["level"] for n in names]
        same = np.mean([a == b for a, b in zip(lp, lg)])
        w1 = np.mean([abs(LEVEL_ORDER.index(a) - LEVEL_ORDER.index(b)) <= 1 for a, b in zip(lp, lg)])
        return float(same), float(w1)

    A = load_rules()
    B = copy.deepcopy(A)
    val = lst("val")
    thr = {}
    for c in B["classes"]:
        a = [info(n, True)["class_area_pct"][c] for n in val if c in info(n, True)["class_area_pct"]]
        if a:
            B["classes"][c]["large_area_pct"] = round(float(np.percentile(a, 75)), 1)
        thr[c] = (A["classes"][c]["large_area_pct"], B["classes"][c]["large_area_pct"], len(a))
    va, vb = agreement(val, A), agreement(val, B)
    win = "B" if vb[0] > va[0] + 0.005 else "A"
    md = ["# Severity re-check for solar2 (app conf %s)" % conf, "",
          f"Validation list: {len(val)} pictures. Model levels (solar2) vs ground-truth levels.", "",
          "| Class | A: current 'large' % (solar1 val) | B: 'large' % on solar2 val | val pictures with class |",
          "|---|---|---|---|"]
    md += [f"| {c} | {a} | {b} | {n} |" for c, (a, b, n) in thr.items()]
    md += ["", f"VALIDATION agreement: A same level {100 * va[0]:.1f} % (within one {100 * va[1]:.1f} %), "
               f"B same level {100 * vb[0]:.1f} % (within one {100 * vb[1]:.1f} %).",
           f"**Chosen: {'B (new thresholds)' if win == 'B' else 'A (keep current rules - no change needed)'}** "
           "(B must beat A by more than 0.5 points).", "", "## Test - measured only", "",
           "| Test set | pictures | same level | within one level |", "|---|---|---|---|"]
    R = B if win == "B" else A
    for k in ["test_old", "test_old_clean", "test_new_all"]:
        s, w1 = agreement(lst(k), R)
        md.append(f"| {k} | {len(lst(k))} | {100 * s:.1f} % | {100 * w1:.1f} % |")
    if win == "B":
        B["version"] = f"solar-2.0 (calibrated on solar2 Validation list, solar2 @ {conf})"
        RULES_PATH.write_text(json.dumps(B, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        md.append("\nRules written to app/severity_rules.json (old: severity_rules.before_solar2_2026-12-14.json).")
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
