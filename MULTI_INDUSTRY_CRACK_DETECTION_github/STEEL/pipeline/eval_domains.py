r"""Pixel-level test of one or more YOLO checkpoints, SEPARATELY for each kind of crack image.

Test sets (each = images\ + masks\ with the same file names, masks 0/255):
  ours      DATASET\Test                                  (our original steel photos, 530)
  zenodo    models_data\extra_tiles\zenodo\test   (weld microscopy, wire 3 only)
  csb       models_data\extra_tiles\csb\test      (steel bridges)
  roboflow  models_data\extra_tiles\roboflow\test (small mixed sets)
Same metric as improve_detection.py: TP/FP/FN summed over all pixels of a set.

Run:  .\.venv\Scripts\python.exe pipeline\eval_domains.py <ckpt1> [<ckpt2> ...]
Writes results\domain_comparison.md / .json
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, free_gpu, load_yolo  # noqa: E402

TILES = Path(__file__).resolve().parents[1] / "models_data" / "extra_tiles"
SETS = {"ours": ROOT / "DATASET/Test", "zenodo": TILES / "zenodo/test", "csb": TILES / "csb/test",
        "roboflow": TILES / "roboflow/test"}
CONFS = [0.15, 0.25]


def evaluate(model, folder):
    acc = {c: np.zeros(3, np.int64) for c in CONFS}
    imgs = sorted((folder / "images").glob("*.png")) + sorted((folder / "images").glob("*.jpg"))
    for p in imgs:
        mp = folder / "masks" / (p.stem + ".png")
        gt = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
        h, w = gt.shape
        res = model.predict(str(p), imgsz=getattr(model, "crack_imgsz", 640), conf=min(CONFS), verbose=False,
                            retina_masks=True)[0]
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
            acc[c] += [np.logical_and(u, gt).sum(), np.logical_and(u, ~gt).sum(), np.logical_and(~u, gt).sum()]
    return acc, len(imgs)


def scores(v):
    tp, fp, fn = (int(x) for x in v)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(p, 4), "recall": round(r, 4), "iou": round(tp / max(tp + fp + fn, 1), 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4)}


def main():
    ckpts = [Path(a) for a in sys.argv[1:]]
    sets = {k: v for k, v in SETS.items() if (v / "images").exists()}
    out, lines = {}, ["# Pixel-level test per kind of crack image", "",
                      "| Model | conf | " + " | ".join(f"{k} IoU | {k} F1 | {k} recall" for k in sets) + " |",
                      "|---|---|" + "---|---|---|" * len(sets)]
    t = time.time()
    for ck in ckpts:
        model = load_yolo(ck)
        res = {}
        for name, folder in sets.items():
            acc, n = evaluate(model, folder)
            res[name] = {"images": n, **{f"conf={c}": scores(acc[c]) for c in CONFS}}
            print(ck.stem, name, n, res[name], flush=True)
        out[str(ck)] = res
        for c in CONFS:
            cells = " | ".join(f"{res[k][f'conf={c}']['iou']} | {res[k][f'conf={c}']['f1']} | {res[k][f'conf={c}']['recall']}"
                               for k in sets)
            lines.append(f"| {ck.stem} | {c} | {cells} |")
        del model
        free_gpu()
    lines += ["", "Images per set: " + ", ".join(f"{k} {out[str(ckpts[0])][k]['images']}" for k in sets),
              f"Time: {round(time.time() - t)} s"]
    (ROOT / "results/domain_comparison.json").write_text(json.dumps(out, indent=2))
    (ROOT / "results/domain_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
