r"""Choose the SOLAR severity 'large_area_pct' thresholds on the VALIDATION split, then measure on TEST.

For each defect class, 'large' = that class covers at least the 75th percentile of its own covered area
(union of its boxes, % of the picture) among Validation pictures that contain it (ground-truth boxes).
Then, on Test, the level from the MODEL's boxes (at the app confidence) is compared with the level from the
GROUND-TRUTH boxes (same rules) -> agreement shows how well the app's severity matches the labels.
Needs results\<model>_eval\preds_val.json / preds_test.json (made by pipeline\eval_solar.py).

Run:  .venv\Scripts\python.exe app\calibrate_severity.py solar1           (writes app\severity_rules.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(APP))
from severity import LEVEL_ORDER, RULES_PATH, classify, load_rules  # noqa: E402
from solar_detect import CLASSES, boxes_to_info  # noqa: E402

PCT = 75


def infos(cache, conf, use_gt):
    out = {}
    for n, d in cache.items():
        if use_gt:
            boxes = [(CLASSES[g[0]], 1.0, *g[1:]) for g in d["gt"]]
        else:
            boxes = [(CLASSES[p[0]], p[1], *p[2:]) for p in d["pred"] if p[1] >= conf]
        out[n] = boxes_to_info(boxes, d["w"], d["h"], conf)[1]
    return out


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "solar1"
    ev = ROOT / "results" / f"{name}_eval"
    conf = json.loads((APP / "config.json").read_text(encoding="utf-8"))["yolo_confidence"]
    val = json.loads((ev / "preds_val.json").read_text())
    test = json.loads((ev / "preds_test.json").read_text())
    rules = load_rules()
    vgt = infos(val, conf, True)
    lines = ["# SOLAR severity calibration", "",
             f"Model `{name}`, app confidence {conf}. Thresholds chosen on the **Validation** split only "
             f"({len(val)} pictures): 'large' = the {PCT}th percentile of the covered area of that class among Validation "
             "pictures that contain it (ground-truth boxes).", "",
             "| Class | Validation pictures with it | median area % | chosen 'large' threshold % |", "|---|---|---|---|"]
    for c in rules["classes"]:
        a = [i["class_area_pct"][c] for i in vgt.values() if c in i["class_area_pct"]]
        thr = round(float(np.percentile(a, PCT)), 1) if a else rules["classes"][c]["large_area_pct"]
        rules["classes"][c]["large_area_pct"] = thr
        lines.append(f"| {c} | {len(a)} | {np.median(a) if a else 0:.1f} | {thr} |")
    rules["version"] = f"solar-1.0 (calibrated on Validation, {name} @ {conf})"
    rules["_help"] = rules["_help"].split(" Calibrated")[0] + (
        f" Calibrated {name} @ conf {conf}: see results/{name}_eval/severity_calibration.md.")

    # measure on TEST: model level vs ground-truth level
    tp, tg = infos(test, conf, False), infos(test, conf, True)
    lp = {n: classify(i, rules)["level"] for n, i in tp.items()}
    lg = {n: classify(i, rules)["level"] for n, i in tg.items()}
    agree = np.mean([lp[n] == lg[n] for n in test])
    within1 = np.mean([abs(LEVEL_ORDER.index(lp[n]) - LEVEL_ORDER.index(lg[n])) <= 1 for n in test])
    lines += ["", f"## Test split ({len(test)} pictures) - measured only, nothing chosen here", "",
              f"Same level as from the ground-truth boxes: **{100 * agree:.1f} %**; within one level: **{100 * within1:.1f} %**.", "",
              "Rows = level from ground-truth boxes, columns = level from the model's boxes.", "",
              "| GT \\ model | " + " | ".join(LEVEL_ORDER) + " | total |", "|---" * (len(LEVEL_ORDER) + 2) + "|"]
    for a in LEVEL_ORDER:
        row = [sum(1 for n in test if lg[n] == a and lp[n] == b) for b in LEVEL_ORDER]
        lines.append(f"| {a} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    dist = {lv: sum(1 for v in lp.values() if v == lv) for lv in LEVEL_ORDER}
    lines += ["", "Share of Test pictures per level (model): " +
              ", ".join(f"{lv} {100 * k / len(test):.1f} %" for lv, k in dist.items())]
    (ev / "severity_calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    RULES_PATH.write_text(json.dumps(rules, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
