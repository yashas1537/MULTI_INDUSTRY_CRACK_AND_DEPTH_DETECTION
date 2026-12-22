r"""Cheap detection improvements: confidence threshold + merging broken crack pieces (post-processing).

Fair method: settings are CHOSEN on the Validation split, then MEASURED on the Test split
(choosing on Test would make the Test score look better than it really is).
Pixel metrics use the same logic as part1_yolo_eval.py (TP/FP/FN summed over all images).

Run:  .\.venv\Scripts\python.exe pipeline\improve_detection.py [checkpoint]
Writes results\model_comparison.md and results\model_comparison.json
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, YOLO_CKPT, free_gpu, load_yolo  # noqa: E402

CONFS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
GAPS = [0, 3, 5, 7, 9]          # closing kernel size in px (0 = no merging)


def close(mask, k):
    if k == 0:
        return mask
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, ker) > 0


def evaluate(model, split):
    """Return {(conf, gap): [tp, fp, fn, n_pred_components, n_gt_components]} over one split."""
    acc = {(c, g): np.zeros(5, np.int64) for c in CONFS for g in GAPS}
    imgs = sorted((ROOT / f"DATASET/{split}/images").glob("*.png"))
    for p in imgs:
        gt = cv2.imread(str(ROOT / f"DATASET/{split}/masks" / p.name), cv2.IMREAD_GRAYSCALE) > 127
        n_gt = cv2.connectedComponents(gt.astype(np.uint8))[0] - 1
        res = model.predict(str(p), imgsz=getattr(model, "crack_imgsz", 640), conf=min(CONFS), verbose=False, retina_masks=True)[0]
        h, w = gt.shape
        inst = []
        if res.masks is not None:
            for m, c in zip(res.masks.data.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                m = m > 0.5
                if m.shape != (h, w):
                    m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                inst.append((float(c), m))
        for c in CONFS:
            u = np.zeros((h, w), bool)
            for cc, m in inst:
                if cc >= c:
                    u |= m
            for g in GAPS:
                pm = close(u, g)
                n_pred = cv2.connectedComponents(pm.astype(np.uint8))[0] - 1
                acc[(c, g)] += [np.logical_and(pm, gt).sum(), np.logical_and(pm, ~gt).sum(),
                                np.logical_and(~pm, gt).sum(), n_pred, n_gt]
    return acc, len(imgs)


def scores(v):
    tp, fp, fn, npred, ngt = (int(x) for x in v)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(p, 4), "recall": round(r, 4), "iou": round(tp / max(tp + fp + fn, 1), 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4), "pred_pieces": npred, "gt_pieces": ngt}


def main():
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else YOLO_CKPT
    tag = "" if ckpt.resolve() == YOLO_CKPT.resolve() else "_" + ckpt.stem   # other model -> separate files
    t = time.time()
    model = load_yolo(ckpt)
    val, nv = evaluate(model, "Validation")
    test, nt = evaluate(model, "Test")
    del model
    free_gpu()
    vs = {k: scores(v) for k, v in val.items()}
    ts = {k: scores(v) for k, v in test.items()}
    base = (0.25, 0)
    best = max(vs, key=lambda k: (vs[k]["f1"], vs[k]["iou"]))
    out = {"checkpoint": str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt),
           "baseline_setting": {"conf": base[0], "merge_gap_px": base[1]},
           "best_on_validation": {"conf": best[0], "merge_gap_px": best[1]},
           "validation": {f"conf={c} gap={g}": vs[(c, g)] for c, g in vs},
           "test": {f"conf={c} gap={g}": ts[(c, g)] for c, g in ts},
           "seconds": round(time.time() - t)}
    (ROOT / f"results/model_comparison{tag}.json").write_text(json.dumps(out, indent=2))

    def row(name, k):
        v, s = vs[k], ts[k]
        return (f"| {name} | conf {k[0]}, merge gap {k[1]} px | {v['iou']} | {v['f1']} | **{s['iou']}** | **{s['f1']}** "
                f"| {s['precision']} | {s['recall']} | {s['pred_pieces']} / {s['gt_pieces']} |")

    d_iou = ts[best]["iou"] - ts[base]["iou"]
    d_f1 = ts[best]["f1"] - ts[base]["f1"]
    clearly = d_iou >= 0.005 and d_f1 >= 0.003
    lines = ["# Model / setting comparison (pixel level)", "",
             f"Checkpoint: `{out['checkpoint']}` — Validation {nv} images (used to CHOOSE), Test {nt} images (used to MEASURE).",
             "", "| Setting | Values | Val IoU | Val F1 | Test IoU | Test F1 | Test precision | Test recall | Test crack pieces (pred / true) |",
             "|---|---|---|---|---|---|---|---|---|", row("Current app setting (baseline)", base),
             row("Best on Validation", best)]
    top = sorted(vs, key=lambda k: -vs[k]["f1"])[:6]
    lines += ["", "Other good settings on Validation:", "", "| Values | Val IoU | Val F1 | Test IoU | Test F1 |",
              "|---|---|---|---|---|"]
    lines += [f"| conf {k[0]}, gap {k[1]} | {vs[k]['iou']} | {vs[k]['f1']} | {ts[k]['iou']} | {ts[k]['f1']} |" for k in top]
    lines += ["", f"Change on Test (best vs baseline): IoU {d_iou:+.4f}, F1 {d_f1:+.4f}.",
              f"**Decision: {'use the new setting' if clearly else 'keep the current setting'}** "
              f"(rule: use only if clearly better on Test — IoU +0.005 and F1 +0.003 or more)."]
    out["decision"] = {"use_new": clearly, "delta_test_iou": round(d_iou, 4), "delta_test_f1": round(d_f1, 4)}
    (ROOT / f"results/model_comparison{tag}.json").write_text(json.dumps(out, indent=2))
    (ROOT / f"results/model_comparison{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
