r"""Check the rule-based severity thresholds on all Test images (YOLO predictions).

Run:  .\.venv\Scripts\python.exe app\calibrate_severity.py
Writes results\app\severity_calibration.md (metric percentiles + level counts) and .csv.
"""
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent / "pipeline"))
sys.path.insert(0, str(APP))
from common import ROOT, free_gpu, load_yolo, yolo_on_image  # noqa: E402
from severity import classify, crack_metrics, load_rules  # noqa: E402

OUT = ROOT / "results/app"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rules = load_rules()
    cfg = json.loads((APP / "config.json").read_text(encoding="utf-8"))
    model = load_yolo(ROOT / cfg["yolo_checkpoint"])  # same model as the app
    print("Model:", cfg["yolo_checkpoint"])
    rows = []
    for p in sorted((ROOT / "DATASET/Test/images").glob("*.png")):
        mask, info = yolo_on_image(model, cv2.imread(str(p)), source=p.name)
        m = crack_metrics(mask, info)
        s = classify(m, rules)
        rows.append({"image": p.name, **m, "score": s["score"], "level": s["level"]})
    del model
    free_gpu()
    keys = ["crack_count", "longest_length_pct", "max_width_px", "total_area_pct", "branch_points", "score"]
    lines = ["# Severity rule calibration (Test split, YOLO predictions)", "",
             f"Rules version: {rules.get('version')}", "", "| Metric | 25% | 50% | 75% | 90% | 97% | max |",
             "|---|---|---|---|---|---|---|"]
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        q = np.percentile(v, [25, 50, 75, 90, 97, 100])
        lines.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in q) + " |")
    cnt = collections.Counter(r["level"] for r in rows)
    lines += ["", "| Level | Images | Share |", "|---|---|---|"]
    for lv in ["None", "Low", "Medium", "High", "Critical"]:
        lines.append(f"| {lv} | {cnt.get(lv, 0)} | {100 * cnt.get(lv, 0) / len(rows):.1f}% |")
    examples = {lv: [r["image"] for r in rows if r["level"] == lv][:6] for lv in cnt}
    lines += ["", "Examples: " + json.dumps(examples)]
    (OUT / "severity_calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import csv
    with open(OUT / "severity_calibration.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
