r"""Test-time flips + 2-model ensemble (no training). Same file in the STEEL and CONCRETE projects.

For every picture, each "view" gives a score map: score = highest YOLO confidence of a crack mask that covers the
pixel (0 = no crack). Views: A = app model, Ah / Av = app model on the left-right / up-down flipped picture (mask
flipped back), B / Bh / Bv = the same for a second model. A group of views is combined by MEAN or MAX of the score
maps, then a pixel is "crack" if the combined score >= t. The app's current method (A only, MAX, t = app confidence,
plus the tiles quick fix when it is on) is one of the candidates, so "no change" can win.

Choice: best mean F1 over the Validation sets (same rule as multiscale_eval.py). Then measured on the Test sets.
Pixel level, TP/FP/FN summed over all pixels of a set. Pixel counts are kept as histograms of the combined score
(0.01 steps), so every threshold is scored in one pass.

Run:  .\.venv\Scripts\python.exe pipeline\tta_eval.py --second <checkpoint of model B> [--limit N]
Writes results\tta\tta_eval.md / .json. The app config is NOT changed.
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
from multiscale_eval import load, scores, sets_for_project  # noqa: E402

OUT = ROOT / "results/tta"
BINS = 101
GROUPS = {"A": ("A",), "A+flipLR": ("A", "Ah"), "A+flipLR+flipUD": ("A", "Ah", "Av"), "A+B": ("A", "B"),
          "A+B+flipLR": ("A", "Ah", "B", "Bh"), "A+B+all flips": ("A", "Ah", "Av", "B", "Bh", "Bv")}
RULES = ("max", "mean")
THRS = [round(float(x), 2) for x in np.arange(0.05, 0.71, 0.05)]


def score_map(model, img, conf_low, flip=None):
    im = img if flip is None else np.ascontiguousarray(cv2.flip(img, flip))
    s = np.zeros(img.shape[:2], np.float32)
    for c, m in ms._predict(model, im, int(getattr(model, "crack_imgsz", 640)), conf_low):
        if flip is not None:
            m = cv2.flip(m.astype(np.uint8), flip) > 0
        np.maximum(s, np.where(m, c, 0).astype(np.float32), out=s)
    return s


def hist_add(acc, key, comb, gt):
    q = np.clip((comb * 100 + 1e-4).astype(np.int32), 0, BINS - 1)
    acc.setdefault(key, np.zeros((2, BINS), np.int64))
    acc[key][0] += np.bincount(q[gt], minlength=BINS)
    acc[key][1] += np.bincount(q[~gt], minlength=BINS)


def counts_at(h, t):
    k = int(round(t * 100))
    tp, fp = h[0, k:].sum(), h[1, k:].sum()
    return np.array([tp, fp, h[0].sum() - tp])


def evaluate(models, items, conf_low, tiles_cfg, limit):
    acc, t0 = {}, time.time()
    for ip, gp in (items[:limit] if limit else items):
        if gp is None:
            continue
        img, gt = load(ip, gp)
        maps = {}
        for k, m in models.items():
            maps[k] = score_map(m, img, conf_low)
            maps[k + "h"] = score_map(m, img, conf_low, 1)
            maps[k + "v"] = score_map(m, img, conf_low, 0)
        forced = None
        if tiles_cfg and min(img.shape[:2]) >= 1000:       # app quick fix: tile cracks >= extra_conf always kept
            p = ms.run_passes(models["A"], img, tiles_cfg, shrink=(), tiles=True)
            forced = ms.union_of({"tiles": p.get("tiles", [])}, tiles_cfg, tiles_cfg)
        for g, views in GROUPS.items():
            if any(v not in maps for v in views):
                continue
            st = np.stack([maps[v] for v in views])
            for r in RULES:
                if r == "mean" and len(views) == 1:
                    continue
                comb = st.max(0) if r == "max" else st.mean(0)
                if forced is not None:
                    comb = np.where(forced, 1.0, comb)
                hist_add(acc, (g, r), comb, gt)
    return acc, round(time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--second", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = json.loads((ROOT / "app/config.json").read_text(encoding="utf-8"))
    conf = float(cfg["yolo_confidence"])
    msc = cfg.get("multiscale", {})
    tiles_cfg = float(msc.get("extra_conf") or conf) if msc.get("enabled") and msc.get("tiles") else None
    models = {"A": load_yolo(ROOT / cfg["yolo_checkpoint"])}
    if a.second:
        models["B"] = load_yolo(Path(a.second) if Path(a.second).is_absolute() else ROOT / a.second)
    val, test = sets_for_project()
    OUT.mkdir(parents=True, exist_ok=True)
    raw = {"val": {}, "test": {}}
    for split, sets in (("val", val), ("test", test)):
        for name, items in sets.items():
            if not any(gp is not None for _, gp in items):
                continue
            acc, secs = evaluate(models, items, 0.05, tiles_cfg, a.limit)
            raw[split][name] = acc
            print(split, name, len(items), f"{secs} s", flush=True)
    cands = [(g, r, t) for (g, r) in raw["val"][next(iter(raw["val"]))] for t in THRS]
    current = ("A", "max", round(conf, 2))
    if current not in cands:
        cands.append(current)

    def mean_f1(split, c):
        return float(np.mean([scores(counts_at(raw[split][n][(c[0], c[1])], c[2]))["f1"] for n in raw[split]]))

    val_f1 = {c: mean_f1("val", c) for c in cands}
    best = max(cands, key=lambda c: val_f1[c])
    best_flip_only = max([c for c in cands if "B" not in c[0]], key=lambda c: val_f1[c])
    res = {"model_A": cfg["yolo_checkpoint"], "model_B": a.second, "app_conf": conf, "tiles_extra_conf": tiles_cfg,
           "current": list(current), "chosen": list(best), "chosen_without_B": list(best_flip_only),
           "val_mean_f1": {"current": round(val_f1[current], 4), "chosen": round(val_f1[best], 4),
                           "chosen_without_B": round(val_f1[best_flip_only], 4)},
           "top10_val": [[*c, round(val_f1[c], 4)] for c in sorted(cands, key=lambda c: -val_f1[c])[:10]], "sets": {}}
    for split in ("val", "test"):
        for n, acc in raw[split].items():
            res["sets"][f"{split}:{n}"] = {k: scores(counts_at(acc[(c[0], c[1])], c[2]))
                                         for k, c in (("current", current), ("chosen", best), ("chosen_without_B", best_flip_only))}
    (OUT / "tta_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = [f"# Flips + 2-model ensemble (no training) - {ROOT.name}", "",
         f"A = `{cfg['yolo_checkpoint']}`, B = `{a.second or '-'}`. Current app method = {current}"
         f"{' + tiles quick fix' if tiles_cfg else ''}.",
         f"Chosen on Validation (best mean F1): **{best}** (val mean F1 {val_f1[best]:.4f} vs current {val_f1[current]:.4f}); "
         f"best without model B: {best_flip_only} ({val_f1[best_flip_only]:.4f}).", "",
         "| Set | Current P / R / IoU / F1 | Chosen P / R / IoU / F1 | Without B P / R / IoU / F1 |", "|---|---|---|---|"]
    for k, v in res["sets"].items():
        L.append(f"| {k} | " + " | ".join(f"{v[x]['precision']} / {v[x]['recall']} / **{v[x]['iou']}** / {v[x]['f1']}"
                                          for x in ("current", "chosen", "chosen_without_B")) + " |")
    (OUT / "tta_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    free_gpu()


if __name__ == "__main__":
    main()
