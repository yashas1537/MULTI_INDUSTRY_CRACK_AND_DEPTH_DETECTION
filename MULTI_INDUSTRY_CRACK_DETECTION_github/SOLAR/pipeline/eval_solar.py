r"""Evaluate a SOLAR detection model (e.g. solar1) - honest split use:
  1. Validation only: choose the confidence threshold (best mean F1 over the 5 defect classes + Non Defective,
     box IoU >= 0.5).
  2. Test: Ultralytics val (per-class precision, recall, mAP50, mAP50-95, confusion matrix) + our own P/R/F1 at the
     chosen confidence + example pictures (ground truth vs prediction).
Predictions at conf 0.01 for val and test are cached (preds_val.json / preds_test.json) for calibrate_severity.py.

Run:  .venv\Scripts\python.exe pipeline\eval_solar.py PROJECT\SOLAR_CRACK_AI\checkpoints\solar1\solar1_best.pt
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "app"))
DATA = ROOT / "models_data/yolo_solar"
NAMES = ["Bird Drop", "Defective", "Dusty", "Non Defective", "Physical Damage", "Snow"]
CONFS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]


def gt_boxes(lbl, w, h):
    out = []
    if lbl.exists():
        for line in lbl.read_text().split("\n"):
            p = line.split()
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


def predict_split(model, split):
    out = {}
    for p in sorted((DATA / split / "images").iterdir()):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        r = model.predict(img, imgsz=640, conf=0.01, verbose=False)[0]
        preds = [(int(k), float(c), *map(float, b)) for b, c, k in
                 zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]
        out[p.name] = {"w": w, "h": h, "pred": preds,
                       "gt": gt_boxes(DATA / split / "labels" / (p.stem + ".txt"), w, h)}
    return out


def prf(cache, conf):
    """Per-class TP/FP/FN at IoU 0.5 (greedy by confidence)."""
    tp, fp, fn = np.zeros(6), np.zeros(6), np.zeros(6)
    for d in cache.values():
        for c in range(6):
            P = sorted([p for p in d["pred"] if p[0] == c and p[1] >= conf], key=lambda p: -p[1])
            G = [g for g in d["gt"] if g[0] == c]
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
                    tp[c] += 1
                else:
                    fp[c] += 1
            fn[c] += len(G) - len(used)
    P = tp / np.maximum(tp + fp, 1)
    R = tp / np.maximum(tp + fn, 1)
    F = 2 * P * R / np.maximum(P + R, 1e-9)
    return P, R, F


def draw(img, boxes, colour_of, gt):
    o = img.copy()
    for b in boxes:
        c = b[0]
        x1, y1, x2, y2 = map(int, (b[1:] if gt else b[2:]))
        col = colour_of(NAMES[c])
        cv2.rectangle(o, (x1, y1), (x2, y2), col, 2)
        t = NAMES[c] + ("" if gt else f" {b[1]:.2f}")
        cv2.putText(o, t, (x1 + 2, max(12, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(o, t, (x1 + 2, max(12, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return o


def main():
    from ultralytics import YOLO
    from solar_detect import CLASS_BGR
    ckpt = Path(sys.argv[1])
    name = ckpt.stem.replace("_best", "")
    out = ROOT / "results" / f"{name}_eval"
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(ckpt))

    # 1. choose confidence on Validation
    val = predict_split(model, "val")
    (out / "preds_val.json").write_text(json.dumps(val))
    rows, best = [], None
    for c in CONFS:
        P, R, F = prf(val, c)
        rows.append((c, P.mean(), R.mean(), F.mean()))
        if best is None or F.mean() > best[1]:
            best = (c, F.mean())
    conf = best[0]
    md = ["# Confidence threshold chosen on the VALIDATION split", "",
          f"Model `{ckpt.name}`; boxes matched per class at IoU >= 0.5. Mean over the 6 classes.", "",
          "| conf | mean precision | mean recall | mean F1 |", "|---|---|---|---|"]
    md += [f"| {c} | {p:.3f} | {r:.3f} | {f:.3f}{' **(chosen)**' if c == conf else ''} |" for c, p, r, f in rows]
    (out / "confidence_choice.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # 2. Test: Ultralytics metrics + our P/R/F1 at the chosen confidence
    test = predict_split(model, "test")
    (out / "preds_test.json").write_text(json.dumps(test))
    m = model.val(data=str(DATA / "data.yaml"), split="test", imgsz=640, batch=8, workers=0, plots=True,
                  project=str(out), name="ultralytics_test", exist_ok=True, verbose=False)
    P, R, F = prf(test, conf)
    per = []
    for i, c in enumerate(NAMES):
        j = list(m.box.ap_class_index).index(i) if i in list(m.box.ap_class_index) else None
        per.append({"class": c, "precision": float(m.box.p[j]) if j is not None else None,
                    "recall": float(m.box.r[j]) if j is not None else None,
                    "mAP50": float(m.box.ap50[j]) if j is not None else None,
                    "mAP50_95": float(m.box.ap[j]) if j is not None else None,
                    "gt_boxes": int(sum(1 for d in test.values() for g in d["gt"] if g[0] == i)),
                    f"P@{conf}": round(float(P[i]), 3), f"R@{conf}": round(float(R[i]), 3), f"F1@{conf}": round(float(F[i]), 3)})
    res = {"model": str(ckpt), "chosen_conf_on_val": conf, "test_images": len(test),
           "all": {"precision": float(m.box.mp), "recall": float(m.box.mr), "mAP50": float(m.box.map50),
                   "mAP50_95": float(m.box.map)}, "per_class": per}
    (out / "metrics_test.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    t = ["# " + name + " - TEST split results (" + str(len(test)) + " pictures, never used for training or choosing)", "",
         "Ultralytics metrics (precision/recall at Ultralytics' best-F1 point; mAP over all confidences) and our own "
         f"precision / recall / F1 at the confidence chosen on Validation ({conf}).", "",
         f"| Class | GT boxes | Precision | Recall | mAP50 | mAP50-95 | P@{conf} | R@{conf} | F1@{conf} |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in per:
        t.append(f"| {r['class']} | {r['gt_boxes']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['mAP50']:.3f} | "
                 f"{r['mAP50_95']:.3f} | {r[f'P@{conf}']} | {r[f'R@{conf}']} | {r[f'F1@{conf}']} |")
    a = res["all"]
    t.append(f"| **All** | {sum(r['gt_boxes'] for r in per)} | {a['precision']:.3f} | {a['recall']:.3f} | "
             f"{a['mAP50']:.3f} | {a['mAP50_95']:.3f} | {P.mean():.3f} | {R.mean():.3f} | {F.mean():.3f} |")
    t += ["", "Confusion matrix: `ultralytics_test/confusion_matrix_normalized.png` (and `confusion_matrix.png`)."]
    (out / "test_results.md").write_text("\n".join(t) + "\n", encoding="utf-8")

    # 3. example pictures: 12 test pictures, left = ground truth, right = prediction at the chosen conf
    def col(n):
        return CLASS_BGR[n]
    rng = np.random.default_rng(7)
    names = sorted(test)
    pick = []
    for c in range(6):                                   # 2 per class
        cand = [n for n in names if any(g[0] == c for g in test[n]["gt"]) and n not in pick]
        pick += list(rng.choice(cand, size=min(2, len(cand)), replace=False))
    tiles = []
    for n in pick:
        img = cv2.imread(str(DATA / "test/images" / n))
        a = draw(img, test[n]["gt"], col, True)
        b = draw(img, [p for p in test[n]["pred"] if p[1] >= conf], col, False)
        pair = np.hstack([a, np.full((img.shape[0], 6, 3), 255, np.uint8), b])
        pair = cv2.resize(pair, (2 * 320 + 3, 320))
        cv2.rectangle(pair, (0, 0), (pair.shape[1], 18), (30, 30, 30), -1)
        cv2.putText(pair, f"{n[:28]}   left = ground truth   right = {name} @ {conf}", (4, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(pair)
    rows_img = [np.hstack(tiles[i:i + 2]) if i + 1 < len(tiles) else np.hstack([tiles[i], np.full_like(tiles[i], 255)])
                for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(out / "examples_test.jpg"), np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
