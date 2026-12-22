r"""Quick fix test (no training): normal detection vs multi-scale detection (pipeline\multiscale.py).

Uses THIS project's app model + confidence (app\config.json). Settings are CHOSEN on the Validation sets
(best mean F1 over the validation sets) and then MEASURED on the Test sets. Pixel level: TP/FP/FN summed over all
pixels of a set -> precision, recall, IoU, F1. "Wide-crack pictures" = pictures whose ground-truth crack is wider
than 2 % of the short side (about 10 px on a 512-px picture); reported separately.

Run:  .\.venv\Scripts\python.exe pipeline\multiscale_eval.py [--limit N] [--sets name,name]
Writes results\multiscale\multiscale_eval.md/.json + examples\*.png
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
import multiscale as ms  # noqa: E402

OUT = ROOT / "results/multiscale"
WIDE = 0.02
MAX_SIDE = 2048                     # the apps also shrink photos to at most 2048 px


def folder_set(folder, mask_ext=".png"):
    imgs = sorted((folder / "images").glob("*.png")) + sorted((folder / "images").glob("*.jpg"))
    return [(p, folder / "masks" / (p.stem + mask_ext)) for p in imgs]


def ozgenel_full(split):
    """Full-size Özgenel photos of one split (photo numbers taken from that split's tiles)."""
    base = ROOT / "models_data/datasets/ozgenel_extract"
    nums = sorted({p.name.split("_")[1] for p in (ROOT / "models_data/ozgenel_tiles" / split / "images").glob("oz_*")})
    return [(base / "rgb" / f"{n}.jpg", base / "BW" / f"{n}.jpg") for n in nums if (base / "rgb" / f"{n}.jpg").exists()]


def sets_for_project():
    if (ROOT / "DATASET").exists():                    # STEEL project
        et = ROOT / "models_data/extra_tiles"
        val = {"steel_ours_val": folder_set(ROOT / "DATASET/Validation"),
               "zenodo_val": folder_set(et / "zenodo/val"), "csb_tiles_val": folder_set(et / "csb/val")}
        test = {"steel_ours_test": folder_set(ROOT / "DATASET/Test"),
                "zenodo_test": folder_set(et / "zenodo/test"), "csb_tiles_test": folder_set(et / "csb/test")}
        for split, d in (("val", val), ("test", test)):
            full = ROOT / f"models_data/csb_full/{split}"
            if full.exists():
                d[f"csb_full_{split}"] = folder_set(full)
    else:                                               # CONCRETE project
        md = ROOT / "models_data"
        val = {"crackseg9k_val": folder_set(md / "yolo_concrete/val"), "ozgenel_tiles_val": folder_set(md / "ozgenel_tiles/val"),
               "ozgenel_full_val": ozgenel_full("val")}
        test = {"crackseg9k_test": folder_set(md / "yolo_concrete/test"), "ozgenel_tiles_test": folder_set(md / "ozgenel_tiles/test"),
                "ozgenel_full_test": ozgenel_full("test")}
        # new sets (14 Dec 2026): deepcrack/sut_full by make_bigcrack_concrete.py, the 3 Mendeley sets by make_mendeley_concrete.py
        for name in ("deepcrack", "sut_full", "damsegment", "mdmcs", "rc1841"):
            for split, d in (("val", val), ("test", test)):
                f = md / "newcon_eval" / name / split
                if f.exists():
                    d[f"{name}_{split}"] = folder_set(f)
    big = ROOT.parent / "big_crack_examples" / ("steel" if (ROOT / "DATASET").exists() else "concrete")
    if big.exists():                                    # user's own examples: TEST ONLY (masks optional)
        test["big_crack_examples"] = [(p, None) for p in sorted(big.iterdir())
                                      if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")]
    return val, test


def configs(base):
    ex = [round(base, 2), round(base + 0.15, 2), round(base + 0.35, 2)]
    out = [("current (whole photo only)", ("whole",), None)]
    for name, use in (("+ shrunk 1/2", ("whole", "shrink0.5")),
                      ("+ shrunk 1/2 + 1/3", ("whole", "shrink0.5", "shrink0.32")),
                      ("+ tiles (big photos)", ("whole", "tiles")),
                      ("+ shrunk 1/2 + 1/3 + tiles", ("whole", "shrink0.5", "shrink0.32", "tiles"))):
        for e in ex:
            out.append((f"{name}, extra conf {e}", use, e))
    return out


def load(img_p, gt_p):
    img = cv2.imread(str(img_p))
    gt = cv2.imread(str(gt_p), cv2.IMREAD_GRAYSCALE) if gt_p is not None else None
    s = MAX_SIDE / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        if gt is not None:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    if gt is not None and gt.shape != img.shape[:2]:
        gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, (gt > 127) if gt is not None else None


def scores(v):
    tp, fp, fn = (int(x) for x in v)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(p, 4), "recall": round(r, 4), "iou": round(tp / max(tp + fp + fn, 1), 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4)}


def evaluate(model, conf, items, cfgs, limit=0, keep_examples=0):
    acc = np.zeros((len(cfgs), 3))
    acc_w = np.zeros((len(cfgs), 3))
    n_w, ex, t0 = 0, [], time.time()
    low = min([conf] + [c[2] for c in cfgs if c[2] is not None])
    for i, (ip, gp) in enumerate(items[:limit] if limit else items):
        img, gt = load(ip, gp)
        passes = ms.run_passes(model, img, low, shrink=(0.5, 0.32), tiles=True)
        wide = gt is not None and ms.gt_width_ratio(gt) >= WIDE
        n_w += wide
        preds = []
        for k, (_, use, e) in enumerate(cfgs):
            u = ms.union_of(passes, conf, e, use)
            u = np.zeros(img.shape[:2], bool) if u is None else u
            preds.append(u)
            if gt is not None:
                v = (np.sum(u & gt), np.sum(u & ~gt), np.sum(~u & gt))
                acc[k] += v
                if wide:
                    acc_w[k] += v
        if keep_examples and (wide or gt is None):
            ex.append((ip, img, gt, preds))
            ex = sorted(ex, key=lambda t: -(t[2].sum() if t[2] is not None else 0))[:keep_examples]
    return acc, acc_w, n_w, ex, round(time.time() - t0)


def example_png(path, img, gt, before, after, title):
    def pan(m, cap, col):
        im = img.copy()
        if m is not None:
            im[m] = (0.35 * im[m] + 0.65 * np.array(col)).astype(np.uint8)
        s = 360 / max(im.shape[:2])
        im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        bar = np.full((28, im.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, cap, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return np.vstack([bar, im])
    ps = [pan(None, "photo", (0, 0, 0))] + ([pan(gt, "ground truth (green)", (0, 200, 0))] if gt is not None else []) + \
         [pan(before, "BEFORE: normal (red)", (0, 0, 255)), pan(after, "AFTER: multi-scale (red)", (0, 0, 255))]
    h = max(p.shape[0] for p in ps)
    ps = [np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)]) for p in ps]
    row = np.hstack([np.hstack([p, np.full((h, 8, 3), 255, np.uint8)]) for p in ps])
    head = np.full((30, row.shape[1], 3), 245, np.uint8)
    cv2.putText(head, title[:110], (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head, row]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sets", default="")
    ap.add_argument("--model", default="", help="checkpoint to test instead of the app model (app config is NOT changed)")
    ap.add_argument("--out", default="", help="output folder instead of results/multiscale")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out)
    cfg = json.loads((ROOT / "app/config.json").read_text(encoding="utf-8"))
    conf = float(cfg["yolo_confidence"])
    if a.model:
        cfg = dict(cfg, yolo_checkpoint=a.model)
    model = load_yolo(ROOT / cfg["yolo_checkpoint"])
    cfgs = configs(conf)
    val, test = sets_for_project()
    if a.sets:
        keep = set(a.sets.split(","))
        val = {k: v for k, v in val.items() if k in keep}
        test = {k: v for k, v in test.items() if k in keep}
    (OUT / "examples").mkdir(parents=True, exist_ok=True)
    res = {"model": cfg["yolo_checkpoint"], "confidence": conf, "wide_threshold": WIDE, "configs": [c[0] for c in cfgs],
           "val": {}, "test": {}}
    for split, sets in (("val", val), ("test", test)):
        for name, items in sets.items():
            acc, acc_w, n_w, ex, secs = evaluate(model, conf, items, cfgs, a.limit, keep_examples=6 if split == "test" else 0)
            res[split][name] = {"images": len(items[:a.limit] if a.limit else items), "wide_images": n_w, "seconds": secs,
                                "all": [scores(v) for v in acc], "wide": [scores(v) for v in acc_w] if n_w else None}
            res[split][name]["_ex"] = ex
            print(f"{split} {name}: {res[split][name]['images']} images ({n_w} wide), {secs} s | current F1 "
                  f"{res[split][name]['all'][0]['f1']}", flush=True)
    # choose on validation: best mean F1 over the validation sets
    vs = [v for v in res["val"].values() if v["all"][0]["f1"] or v["all"][0]["recall"]]
    mean_f1 = [float(np.mean([v["all"][k]["f1"] for v in vs])) for k in range(len(cfgs))]
    best = int(np.argmax(mean_f1))
    res["val_mean_f1"] = [round(x, 4) for x in mean_f1]
    res["chosen"] = {"index": best, "name": cfgs[best][0], "passes": list(cfgs[best][1]), "extra_conf": cfgs[best][2]}
    for name, r in res["test"].items():
        for i, (ip, img, gt, preds) in enumerate(r.pop("_ex")):
            example_png(OUT / "examples" / f"{name}_{i + 1}_{Path(ip).stem}.png", img, gt, preds[0], preds[best],
                        f"{name}: {Path(ip).name}  -  chosen: {cfgs[best][0]}")
    for r in res["val"].values():
        r.pop("_ex", None)
    del model
    free_gpu()
    (OUT / "multiscale_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_md(res, cfgs)
    print("CHOSEN:", res["chosen"])


def write_md(res, cfgs):
    b = res["chosen"]["index"]
    L = [f"# Multi-scale detection (quick fix, no training) - {ROOT.name}", "",
         f"Model `{res['model']}` at confidence {res['confidence']}. Setting chosen on Validation (best mean F1): "
         f"**{res['chosen']['name']}**. Wide-crack pictures = ground-truth crack wider than {int(res['wide_threshold'] * 100)} % "
         "of the short side.", "", "## Validation (used to choose)", "",
         "| Setting | mean F1 over val sets |", "|---|---|"]
    L += [f"| {c[0]}{' **(chosen)**' if k == b else ''} | {res['val_mean_f1'][k]} |" for k, c in enumerate(cfgs)]
    for split in ("val", "test"):
        L += ["", f"## {'Test (never used to choose)' if split == 'test' else 'Validation sets in detail'}: current vs chosen", "",
              "| Set | pictures (wide) | Current P / R / IoU / F1 | Multi-scale P / R / IoU / F1 | Wide only: current IoU / F1 | Wide only: multi-scale IoU / F1 |",
              "|---|---|---|---|---|---|"]
        for name, r in res[split].items():
            c, m = r["all"][0], r["all"][b]
            w0 = f"{r['wide'][0]['iou']} / {r['wide'][0]['f1']}" if r["wide"] else "-"
            w1 = f"{r['wide'][b]['iou']} / {r['wide'][b]['f1']}" if r["wide"] else "-"
            L.append(f"| {name} | {r['images']} ({r['wide_images']}) | {c['precision']} / {c['recall']} / {c['iou']} / {c['f1']} | "
                     f"{m['precision']} / {m['recall']} / {m['iou']} / {m['f1']} | {w0} | {w1} |")
    (OUT / "multiscale_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
