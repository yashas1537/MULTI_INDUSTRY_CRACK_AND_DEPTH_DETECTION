r"""Compare solar1 vs solar2 on the SAME test sets, with the SAME code (box IoU >= 0.5, per class).

* Old solar1 test set (328 pictures, unchanged) = main fair test; also its "clean" part (229 pictures that have NO
  flipped/rotated copy in solar1's training data - solar1 saw copies of the other 99 while training).
* New test sets per new dataset (dfs, fault, cracks, birddrop) + all new together.
* AP50 = area under the precision-recall curve (101-point, like Ultralytics/COCO), all confidences >= 0.01.
  Precision / recall at each model's confidence: solar1 0.15 (chosen on its validation earlier, = app setting);
  solar2's confidence is chosen here on the solar2 VALIDATION list (best mean F1), never on test.
* 6 app test pictures: original | solar1 boxes | solar2 boxes.
Run: .\.venv\Scripts\python.exe pipeline\compare_solar2.py   -> results\solar2_compare\
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "models_data/yolo_solar2_clean"
OUT = ROOT / "results/solar2_compare"
NAMES = ["Bird Drop", "Defective", "Dusty", "Non Defective", "Physical Damage", "Snow"]
MODELS = {"solar1": ROOT / "PROJECT/SOLAR_CRACK_AI/checkpoints/solar1/solar1_best.pt",
          "solar2": ROOT / "PROJECT/SOLAR_CRACK_AI/checkpoints/solar2/solar2_best.pt"}
SETS = ["test_old", "test_old_clean", "test_new_all", "test_dfs", "test_fault", "test_cracks", "test_birddrop"]
CONFS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
SIX = ["physical_damage.jpg", "defective.png", "dusty.png", "bird_drop.png", "snow.png", "no_defect_panel.png"]
COL = {"Bird Drop": (203, 64, 224), "Defective": (0, 140, 255), "Dusty": (40, 170, 210), "Non Defective": (60, 180, 60),
       "Physical Damage": (40, 40, 230), "Snow": (230, 190, 60)}


def read_list(k):
    return [Path(p) for p in (D / f"{k}.txt").read_text(encoding="utf-8").split()]


def gt_of(img_path, w, h):
    lab = Path(str(img_path).replace("\\images\\", "\\labels\\")).with_suffix(".txt")
    out = []
    for ln in lab.read_text().split("\n"):
        p = ln.split()
        if len(p) == 5:
            c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
            out.append((c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(cache, names):
    """per class: list of (conf, is_tp) over all predictions, and number of GT boxes."""
    rec = {c: [] for c in range(6)}
    ngt = np.zeros(6, int)
    for n in names:
        d = cache[n]
        for c in range(6):
            P = sorted([p for p in d["pred"] if p[0] == c], key=lambda p: -p[1])
            G = [g for g in d["gt"] if g[0] == c]
            ngt[c] += len(G)
            used = set()
            for p in P:
                best, bj = 0.5, -1
                for j, g in enumerate(G):
                    if j not in used:
                        v = iou(p[2:], g[1:])
                        if v >= best:
                            best, bj = v, j
                if bj >= 0:
                    used.add(bj)
                rec[c].append((p[1], bj >= 0))
    return rec, ngt


def ap50(items, n):
    if n == 0:
        return None
    if not items:
        return 0.0
    items = sorted(items, key=lambda t: -t[0])
    tp = np.cumsum([t[1] for t in items])
    fp = np.cumsum([not t[1] for t in items])
    rec = tp / n
    prec = tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def scores(cache, names, conf):
    rec, ngt = match(cache, names)
    rows = []
    for c in range(6):
        tp = sum(1 for s, t in rec[c] if s >= conf and t)
        fp = sum(1 for s, t in rec[c] if s >= conf and not t)
        n = int(ngt[c])
        P = tp / max(tp + fp, 1)
        R = tp / n if n else None
        rows.append({"class": NAMES[c], "gt": n, "P": P if (tp + fp) or n else None, "R": R, "AP50": ap50(rec[c], n),
                     "F1": (2 * P * R / (P + R) if R is not None and P + R > 0 else (0.0 if n else None))})
    return rows


def mean(rows, k):
    v = [r[k] for r in rows if r[k] is not None and r["gt"] > 0]
    return float(np.mean(v)) if v else None


def predict_all(model, paths):
    out = {}
    for p in paths:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        r = model.predict(img, imgsz=640, conf=0.01, verbose=False)[0]
        out[str(p)] = {"pred": [(int(k), float(c), *map(float, b)) for b, c, k in
                                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())],
                       "gt": gt_of(p, w, h)}
    return out


def draw(img, preds, conf, title):
    o = img.copy()
    for k, c, x1, y1, x2, y2 in preds:
        if c < conf:
            continue
        n = NAMES[k]
        cv2.rectangle(o, (int(x1), int(y1)), (int(x2), int(y2)), COL[n], 2)
        t = f"{n} {c:.2f}"
        cv2.putText(o, t, (int(x1) + 2, max(12, int(y1) + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(o, t, (int(x1) + 2, max(12, int(y1) + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    o = cv2.resize(o, (400, int(400 * o.shape[0] / o.shape[1])))
    cv2.rectangle(o, (0, 0), (400, 20), (30, 30, 30), -1)
    cv2.putText(o, title, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return o


def fmt(v):
    return "–" if v is None else f"{v:.3f}"


def main():
    from ultralytics import YOLO
    OUT.mkdir(parents=True, exist_ok=True)
    lists = {k: read_list(k) for k in SETS + ["val"]}
    allp = sorted({p for v in lists.values() for p in v})
    caches, confs = {}, {"solar1": 0.15}
    for m, ck in MODELS.items():
        f = OUT / f"preds_{m}.json"
        if f.exists():
            caches[m] = json.loads(f.read_text())
        else:
            caches[m] = predict_all(YOLO(str(ck)), allp)
            f.write_text(json.dumps(caches[m]))
        print(m, "predicted", len(caches[m]), flush=True)
    # solar2 confidence: chosen on the solar2 validation list only
    vnames = [str(p) for p in lists["val"]]
    choice = []
    for c in CONFS:
        r = scores(caches["solar2"], vnames, c)
        choice.append((c, mean(r, "F1")))
    confs["solar2"] = max(choice, key=lambda t: t[1])[0]
    res = {"conf": confs, "conf_choice_solar2_on_val": choice, "sets": {}}
    md = ["# solar1 vs solar2 - same test sets, same code", "",
          f"Box IoU >= 0.5 per class. AP50 over all confidences; precision (P) / recall (R) at each model's confidence: "
          f"solar1 {confs['solar1']} (app setting), solar2 {confs['solar2']} (chosen on solar2 Validation, mean F1).", ""]
    for s in SETS:
        names = [str(p) for p in lists[s]]
        r1, r2 = scores(caches["solar1"], names, confs["solar1"]), scores(caches["solar2"], names, confs["solar2"])
        res["sets"][s] = {"pictures": len(names), "solar1": r1, "solar2": r2}
        md += [f"## {s} ({len(names)} pictures)", "",
               "| Class | GT boxes | solar1 P | solar2 P | solar1 R | solar2 R | solar1 AP50 | solar2 AP50 | AP50 change |",
               "|---|---|---|---|---|---|---|---|---|"]
        for a, b in zip(r1, r2):
            if a["gt"] == 0:
                continue
            ch = None if a["AP50"] is None else b["AP50"] - a["AP50"]
            md.append(f"| {a['class']} | {a['gt']} | {fmt(a['P'])} | {fmt(b['P'])} | {fmt(a['R'])} | {fmt(b['R'])} | "
                      f"{fmt(a['AP50'])} | {fmt(b['AP50'])} | {'' if ch is None else f'{ch:+.3f}'} |")
        m1, m2 = mean(r1, "AP50"), mean(r2, "AP50")
        md.append(f"| **Mean** | {sum(a['gt'] for a in r1)} | {fmt(mean(r1, 'P'))} | {fmt(mean(r2, 'P'))} | "
                  f"{fmt(mean(r1, 'R'))} | {fmt(mean(r2, 'R'))} | {fmt(m1)} | {fmt(m2)} | {m2 - m1:+.3f} |")
        md.append("")
    # decision helper (the user decides)
    o = res["sets"]["test_old"]
    d = {r1["class"]: r2["AP50"] - r1["AP50"] for r1, r2 in zip(o["solar1"], o["solar2"])}
    dm = mean(o["solar2"], "AP50") - mean(o["solar1"], "AP50")
    dn = mean(res["sets"]["test_new_all"]["solar2"], "AP50") - mean(res["sets"]["test_new_all"]["solar1"], "AP50")
    dc = mean(res["sets"]["test_old_clean"]["solar2"], "AP50") - mean(res["sets"]["test_old_clean"]["solar1"], "AP50")
    rule = {"mean_AP50_change_old_test": dm, "mean_AP50_change_old_clean": dc, "mean_AP50_change_new_tests": dn,
            "bird_drop_change": d["Bird Drop"], "physical_damage_change": d["Physical Damage"],
            "worst_class_change": min(d.values()), "worst_class": min(d, key=d.get)}
    rule["passes"] = bool(dm >= 0.02 and dn > 0 and d["Bird Drop"] > 0 and d["Physical Damage"] > 0
                          and rule["worst_class_change"] > -0.03)
    res["rule"] = rule
    md += ["## Rule check (old test set)", "",
           f"* mean AP50 change: {dm:+.3f} (clean part: {dc:+.3f}); new test sets: {dn:+.3f}",
           f"* Bird Drop {d['Bird Drop']:+.3f}, Physical Damage {d['Physical Damage']:+.3f}; "
           f"worst class: {rule['worst_class']} {rule['worst_class_change']:+.3f}",
           "* Rule used: mean AP50 +0.02 or more on the old test AND better on new tests AND Bird Drop and Physical "
           "Damage better AND no class worse than -0.03.",
           f"* **Result: {'PASSES' if rule['passes'] else 'does NOT pass'}** (the user decides)."]
    (OUT / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "comparison.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    # 6 app test pictures
    rows = []
    for m in MODELS:
        MODELS[m] = YOLO(str(MODELS[m]))
    for f in SIX:
        img = cv2.imread(str(ROOT / "results/app_tests" / f))
        tiles = [draw(img, [], 1, f"before: {f}")]
        for m, mod in MODELS.items():
            r = mod.predict(img, imgsz=640, conf=confs[m], verbose=False)[0]
            pr = [(int(k), float(c), *map(float, b)) for b, c, k in
                  zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]
            tiles.append(draw(img, pr, confs[m], f"{m} @ {confs[m]}: {len(pr)} boxes"))
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        rows.append(np.hstack(tiles))
        rows.append(np.full((8, rows[-1].shape[1], 3), 255, np.uint8))
    cv2.imwrite(str(OUT / "before_after_6_solar1_vs_solar2.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
