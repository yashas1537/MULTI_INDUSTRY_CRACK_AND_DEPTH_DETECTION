r"""Cross-material model comparison: every candidate YOLO model on the STEEL and CONCRETE test sets.

Pixel level (same metric as STEEL\pipeline\eval_domains.py): TP / FP / FN summed over all pixels of a set
-> precision, recall, IoU, F1.  Sets (skipped if that folder is missing, so each project works alone):
  steel_ours     STEEL\DATASET\Test                                 (530 painted-steel photos)
  steel_zenodo   STEEL\models_data\extra_tiles\zenodo\test           (weld microscopy)
  steel_csb      STEEL\models_data\extra_tiles\csb\test              (steel bridges)
  concrete_val   CONCRETE\models_data\yolo_concrete\val              (ONLY to choose the confidence)
  ozgenel_val    CONCRETE\models_data\ozgenel_tiles\val              (ONLY to choose the confidence)
  concrete_test  CONCRETE\models_data\yolo_concrete\test             (CrackSeg9k concrete walls, never used to tune)
  ozgenel_test   CONCRETE\models_data\ozgenel_tiles\test             (Özgenel concrete photos, never used to tune)
Confidence: chosen per model on concrete_val + ozgenel_val together (best F1 of the summed pixels);
steel sets are reported at 0.25 (the steel app setting).
Also saves 5 side-by-side example pictures per material (original | ground truth | each model).

Run:  .\.venv\Scripts\python.exe pipeline\compare_materials.py --models name=path [name=path ...]
      (paths absolute or relative to the MULTI_INDUSTRY_CRACK_DETECTION folder)
Writes results\model_comparison\model_comparison.md / .json + examples\*.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, free_gpu, load_yolo  # noqa: E402

MULTI = ROOT.parent
STEEL, CONCRETE = MULTI / "STEEL", MULTI / "CONCRETE"
SETS = {
    "steel_ours": STEEL / "DATASET/Test",
    "steel_zenodo": STEEL / "models_data/extra_tiles/zenodo/test",
    "steel_csb": STEEL / "models_data/extra_tiles/csb/test",
    "concrete_val": CONCRETE / "models_data/yolo_concrete/val",
    "ozgenel_val": CONCRETE / "models_data/ozgenel_tiles/val",
    "concrete_test": CONCRETE / "models_data/yolo_concrete/test",
    "ozgenel_test": CONCRETE / "models_data/ozgenel_tiles/test",
}
VAL_SETS = ("concrete_val", "ozgenel_val")
CONCRETE_TESTS = {"concrete_test": "CrackSeg9k concrete walls", "ozgenel_test": "Özgenel concrete photos"}
CONFS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50]
STEEL_CONF = 0.25
OUT = ROOT / "results/model_comparison"
EX_SIZE = 256


def images_of(folder):
    return sorted((folder / "images").glob("*.png")) + sorted((folder / "images").glob("*.jpg"))


def predict_instances(model, path, h, w):
    res = model.predict(str(path), imgsz=getattr(model, "crack_imgsz", 640), conf=min(CONFS), verbose=False,
                        retina_masks=True)[0]
    inst = []
    if res.masks is not None:
        for m, c in zip(res.masks.data.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            m = m > 0.5
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            inst.append((float(c), m))
    return inst


def union(inst, conf, h, w):
    u = np.zeros((h, w), bool)
    for c, m in inst:
        if c >= conf:
            u |= m
    return u


def scores(v):
    tp, fp, fn = (int(x) for x in v)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(p, 4), "recall": round(r, 4), "iou": round(tp / max(tp + fp + fn, 1), 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4), "tp": tp, "fp": fp, "fn": fn}


def example_images(folder, n=5):
    """n fixed test images with a clear crack, spread evenly over the set (same pictures for every model)."""
    imgs = images_of(folder)
    good = []
    for p in imgs:
        gt = cv2.imread(str(folder / "masks" / (p.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if gt is not None and (gt > 127).mean() > 0.005:
            good.append(p)
    if not good:
        return []
    idx = np.linspace(0, len(good) - 1, n).round().astype(int)
    return [good[i] for i in dict.fromkeys(idx)]


def panel(img, mask, title, colour=(0, 0, 255)):
    im = cv2.resize(img, (EX_SIZE, EX_SIZE))
    if mask is not None:
        m = cv2.resize(mask.astype(np.uint8), (EX_SIZE, EX_SIZE), interpolation=cv2.INTER_NEAREST) > 0
        im[m] = (0.35 * im[m] + 0.65 * np.array(colour)).astype(np.uint8)
    bar = np.full((26, EX_SIZE, 3), 255, np.uint8)
    cv2.putText(bar, title[:34], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, im])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N images per set")
    ap.add_argument("--out", default=None, help="output folder (default results\\model_comparison)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out)
    models = {}
    for s in a.models:
        name, p = s.split("=", 1)
        p = Path(p)
        models[name] = p if p.is_absolute() else MULTI / p
    sets = {k: v for k, v in SETS.items() if (v / "images").exists()}
    print("Sets:", {k: len(images_of(v)) for k, v in sets.items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "examples").mkdir(exist_ok=True)
    ex_set = {"steel": sets.get("steel_ours"), "concrete": sets.get("concrete_test"), "ozgenel": sets.get("ozgenel_test")}
    ex = {k: example_images(v) if v is not None else [] for k, v in ex_set.items()}
    ex_masks = {}        # (material, image) -> {model: union mask at the conf used}
    result, t0 = {}, time.time()
    for name, ck in models.items():
        model = load_yolo(ck)
        r = {"checkpoint": str(ck.relative_to(MULTI) if ck.is_relative_to(MULTI) else ck),
             "imgsz": getattr(model, "crack_imgsz", 640), "sets": {}}
        raw = {}
        for sname, folder in sets.items():
            acc = {c: np.zeros(3, np.int64) for c in CONFS}
            imgs = images_of(folder)[:a.limit or None]
            t = time.time()
            for p in imgs:
                gt = cv2.imread(str(folder / "masks" / (p.stem + ".png")), cv2.IMREAD_GRAYSCALE) > 127
                h, w = gt.shape
                inst = predict_instances(model, p, h, w)
                for c in CONFS:
                    u = union(inst, c, h, w)
                    acc[c] += [np.logical_and(u, gt).sum(), np.logical_and(u, ~gt).sum(),
                               np.logical_and(~u, gt).sum()]
            raw[sname] = acc
            r["sets"][sname] = {"images": len(imgs), **{f"conf={c}": scores(acc[c]) for c in CONFS}}
            print(f"{name} {sname}: {len(imgs)} images {time.time() - t:.0f} s  conf0.25 "
                  f"{r['sets'][sname]['conf=0.25']}", flush=True)
        vs = [k for k in VAL_SETS if k in raw]
        if vs:   # choose the confidence on Validation only (both concrete val sets, pixels summed)
            best = max(CONFS, key=lambda c: scores(sum(raw[k][c] for k in vs))["f1"])
            r["concrete_conf_chosen_on_val"] = best
            r["val_combined"] = {f"conf={c}": scores(sum(raw[k][c] for k in vs)) for c in CONFS}
        cc = r.get("concrete_conf_chosen_on_val", 0.25)
        conf_for = {"steel": STEEL_CONF, "concrete": cc, "ozgenel": cc}
        for mat, imgs in ex.items():
            for p in imgs:
                img = cv2.imread(str(p))
                h, w = img.shape[:2]
                inst = predict_instances(model, p, h, w)
                ex_masks.setdefault((mat, p), {})[name] = union(inst, conf_for[mat], h, w)
        result[name] = r
        del model
        free_gpu()

    # ---- example pictures: original | ground truth | each model
    for mat, imgs in ex.items():
        for i, p in enumerate(imgs, 1):
            img = cv2.imread(str(p))
            gt = cv2.imread(str(ex_set[mat] / "masks" / (p.stem + ".png")), cv2.IMREAD_GRAYSCALE) > 127
            row = [panel(img, None, "original"), panel(img, gt, "ground truth", (0, 200, 0))]
            for name in models:
                m = ex_masks[(mat, p)][name]
                inter = np.logical_and(m, gt).sum() / max(np.logical_or(m, gt).sum(), 1)
                row.append(panel(img, m, f"{name} IoU {inter:.2f}"))
            cv2.imwrite(str(OUT / "examples" / f"{mat}_{i}_{p.stem[:40]}.png"), np.hstack(row))

    # ---- table
    L = ["# Model comparison - steel and concrete (pixel level)", "",
         f"Date: {time.strftime('%Y-%m-%d %H:%M')}. Time: {round(time.time() - t0)} s. Metric: TP/FP/FN summed over all "
         "pixels of each set (same as STEEL eval_domains.py). Concrete confidence chosen on concrete Validation "
         f"+ Özgenel Validation (best F1 among {CONFS}); concrete Test sets never used for choosing. Steel sets at conf {STEEL_CONF} (steel app).", "",
         "Images: " + ", ".join(f"{k} {len(images_of(v))}" for k, v in sets.items()), "",
         ]
    for tk, title in CONCRETE_TESTS.items():
        if tk not in sets:
            continue
        L += [f"## Concrete Test - {title} ({tk})", "",
              "| Model | conf (from Val) | Precision | Recall | IoU | F1 | IoU at 0.25 | F1 at 0.25 |",
              "|---|---|---|---|---|---|---|---|"]
        for name, r in result.items():
            c = r.get("concrete_conf_chosen_on_val", 0.25)
            s, s25 = r["sets"][tk][f"conf={c}"], r["sets"][tk]["conf=0.25"]
            L.append(f"| {name} | {c} | {s['precision']} | {s['recall']} | {s['iou']} | {s['f1']} | {s25['iou']} | {s25['f1']} |")
        L.append("")
    steel_sets = [k for k in ("steel_ours", "steel_zenodo", "steel_csb") if k in sets]
    if steel_sets:
        L += ["", f"## Steel test sets (conf {STEEL_CONF})", "",
              "| Model | " + " | ".join(f"{k} P | {k} R | {k} IoU | {k} F1" for k in steel_sets) + " |",
              "|---|" + "---|---|---|---|" * len(steel_sets)]
        for name, r in result.items():
            cells = " | ".join("{precision} | {recall} | {iou} | {f1}".format(**r["sets"][k][f"conf={STEEL_CONF}"])
                               for k in steel_sets)
            L.append(f"| {name} | {cells} |")
    L += ["", "Checkpoints: " + "; ".join(f"{n} = {r['checkpoint']} ({r['imgsz']} px)" for n, r in result.items()),
          "", "Example pictures: examples\\ (green = ground truth, red = model)."]
    (OUT / "model_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUT / "model_comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
