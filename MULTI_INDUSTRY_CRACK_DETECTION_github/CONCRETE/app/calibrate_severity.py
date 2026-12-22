r"""Check / choose the CONCRETE rule-based severity thresholds (YOLO predictions of the app model).

Run:  .\.venv\Scripts\python.exe app\calibrate_severity.py [--split val|test] [--model path]
  --split val  (default) -> used to CHOOSE thresholds (Validation images)
  --split test           -> only to REPORT the level shares with the chosen rules (Test is never used to tune)
Images: models_data\yolo_concrete\<split>\images (CrackSeg9k concrete walls) + models_data\ozgenel_tiles\<split>\images
(Ozgenel concrete photos), see make_concrete_dataset.py.
Writes results\app\severity_calibration_<split>.md and .csv.
"""
import argparse
import collections
import csv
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--model", default=None, help="checkpoint (default: yolo_checkpoint in app\\config.json)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rules = load_rules()
    cfg = json.loads((APP / "config.json").read_text(encoding="utf-8"))
    ck = Path(a.model) if a.model else ROOT / cfg["yolo_checkpoint"]
    if not ck.is_absolute():
        ck = ROOT / ck
    model = load_yolo(ck)
    conf = float(cfg.get("yolo_confidence", 0.25))
    print("Model:", ck, "conf", conf)
    rows = []
    for src, folder in (("crackseg9k", "yolo_concrete"), ("ozgenel", "ozgenel_tiles")):
        img_dir = ROOT / "models_data" / folder / a.split / "images"
        for p in sorted(img_dir.glob("*.*")):
            mask, info = yolo_on_image(model, cv2.imread(str(p)), conf=conf, source=p.name)
            m = crack_metrics(mask, info)
            s = classify(m, rules)
            rows.append({"source": src, "image": p.name, **m, "score": s["score"], "level": s["level"]})
    del model
    free_gpu()
    keys = ["crack_count", "longest_length_pct", "max_width_px", "total_area_pct", "branch_points", "score"]
    lines = [f"# Concrete severity rule calibration ({a.split} split, {len(rows)} images, YOLO predictions)", "",
             f"Model: {ck.name} (conf {conf}). Rules version: {rules.get('version')}", "",
             "Only images where the model found a crack are used for the percentiles below.", "",
             "| Metric | 25% | 50% | 75% | 90% | 97% | max |", "|---|---|---|---|---|---|---|"]
    with_crack = [r for r in rows if r["crack_count"] > 0] or rows
    for k in keys:
        v = np.array([r[k] for r in with_crack], float)
        q = np.percentile(v, [25, 50, 75, 90, 97, 100])
        lines.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in q) + " |")
    cnt = collections.Counter(r["level"] for r in rows)
    per = {s: collections.Counter(r["level"] for r in rows if r["source"] == s) for s in ("crackseg9k", "ozgenel")}
    ns = {s: max(1, sum(c.values())) for s, c in per.items()}
    lines += ["", "| Level | Images | Share | CrackSeg9k share | Ozgenel share |", "|---|---|---|---|---|"]
    for lv in ["None", "Low", "Medium", "High", "Critical"]:
        lines.append(f"| {lv} | {cnt.get(lv, 0)} | {100 * cnt.get(lv, 0) / len(rows):.1f}% | "
                     f"{100 * per['crackseg9k'].get(lv, 0) / ns['crackseg9k']:.1f}% | "
                     f"{100 * per['ozgenel'].get(lv, 0) / ns['ozgenel']:.1f}% |")
    examples = {lv: [r["image"] for r in rows if r["level"] == lv][:6] for lv in cnt}
    lines += ["", "Examples: " + json.dumps(examples)]
    (OUT / f"severity_calibration_{a.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUT / f"severity_calibration_{a.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
