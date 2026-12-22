r"""PART 1 - Evaluate the protected YOLO11 crack-segmentation model on the Test split.

What this does (simple version):
  1. Copies Test images into a NEW folder and turns each PNG mask into a YOLO label file
     (outline polygons of every crack region). The original DATASET is never changed.
  2. Runs Ultralytics validation -> precision, recall, mAP50, mAP50-95 for boxes and masks.
  3. Also computes simple pixel-level scores (precision / recall / IoU / F1 of crack pixels).
  4. Saves 5 side-by-side comparison pictures.

Run:  .\.venv\Scripts\python.exe pipeline\part1_yolo_eval.py
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "PROJECT/STEEL_CRACK_AI/checkpoints/protected_baseline/experiment1_best_protected.pt"
TEST_IMG = ROOT / "DATASET/Test/images"
TEST_MASK = ROOT / "DATASET/Test/masks"
OUT = ROOT / "results/yolo_eval"
YOLO_DS = OUT / "yolo_format_test"          # new converted copy of the Test split
CONF = 0.25                                 # project default confidence
MIN_AREA = 10                               # ignore mask specks smaller than this (pixels)


def mask_to_polygons(mask):
    """Return list of normalised polygons (one per crack region) from a 0/255 mask."""
    h, w = mask.shape
    contours, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA or len(c) < 3:
            continue
        pts = c.reshape(-1, 2).astype(np.float32)
        pts[:, 0] /= w
        pts[:, 1] /= h
        polys.append(pts.clip(0, 1))
    return polys


def build_yolo_dataset():
    (YOLO_DS / "images").mkdir(parents=True, exist_ok=True)
    (YOLO_DS / "labels").mkdir(parents=True, exist_ok=True)
    n_obj = 0
    for img in sorted(TEST_IMG.glob("*.png")):
        dst = YOLO_DS / "images" / img.name
        if not dst.exists():
            shutil.copy2(img, dst)
        mask = cv2.imread(str(TEST_MASK / img.name), cv2.IMREAD_GRAYSCALE)
        polys = mask_to_polygons(mask)
        n_obj += len(polys)
        lines = ["0 " + " ".join(f"{v:.6f}" for v in p.flatten()) for p in polys]
        (YOLO_DS / "labels" / (img.stem + ".txt")).write_text("\n".join(lines))
    yaml = YOLO_DS / "data.yaml"
    yaml.write_text(f"# no 'path:' -> Ultralytics uses this file's folder (portable)\ntrain: images\nval: images\ntest: images\nnames:\n  0: crack\n")
    return yaml, n_obj


def pixel_metrics(model, names):
    tp = fp = fn = 0
    for name in names:
        gt = cv2.imread(str(TEST_MASK / name), cv2.IMREAD_GRAYSCALE) > 127
        pred = predict_mask(model, TEST_IMG / name, gt.shape)
        tp += np.logical_and(pred, gt).sum()
        fp += np.logical_and(pred, ~gt).sum()
        fn += np.logical_and(~pred, gt).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"pixel_precision": float(p), "pixel_recall": float(r),
            "pixel_iou": float(tp / max(tp + fp + fn, 1)), "pixel_f1": float(2 * p * r / max(p + r, 1e-9))}


def predict_mask(model, path, shape):
    res = model.predict(str(path), imgsz=640, conf=CONF, verbose=False, retina_masks=True)[0]
    if res.masks is None:
        return np.zeros(shape, bool)
    m = res.masks.data.cpu().numpy().any(axis=0)
    if m.shape != shape:
        m = cv2.resize(m.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    return m


def save_examples(model, names):
    ex_dir = OUT / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        img = cv2.imread(str(TEST_IMG / name))
        gt = cv2.imread(str(TEST_MASK / name), cv2.IMREAD_GRAYSCALE) > 127
        res = model.predict(str(TEST_IMG / name), imgsz=640, conf=CONF, verbose=False, retina_masks=True)[0]
        pred = predict_mask(model, TEST_IMG / name, gt.shape)
        n = 0 if res.boxes is None else len(res.boxes)

        def overlay(mask, color):
            o = img.copy(); o[mask] = (0.45 * o[mask] + 0.55 * np.array(color)).astype(np.uint8); return o

        gt_view = overlay(gt, (0, 255, 0))
        pred_view = overlay(pred, (0, 0, 255))
        both = img.copy()  # agreement view: green = correct, red = extra, blue = missed
        both[pred & gt] = (0, 200, 0); both[pred & ~gt] = (0, 0, 255); both[~pred & gt] = (255, 0, 0)
        panels = [img, gt_view, pred_view, both]
        titles = ["Original", "Ground truth (green)", f"Prediction (red) - {n} cracks", "Green=hit Red=extra Blue=missed"]
        for p, t in zip(panels, titles):
            cv2.rectangle(p, (0, 0), (p.shape[1], 28), (0, 0, 0), -1)
            cv2.putText(p, t, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(ex_dir / f"compare_{Path(name).stem}.png"), np.hstack(panels))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Step 1: converting masks to YOLO labels (new folder) ...")
    yaml, n_obj = build_yolo_dataset()
    print(f"  done - {n_obj} crack regions written as labels")

    model = YOLO(str(CKPT))
    print("Step 2: running YOLO validation on the Test split ...")
    m = model.val(data=str(yaml), split="test", imgsz=640, batch=4, workers=0, conf=0.001, iou=0.7,
                  project=str(OUT), name="ultralytics_val", exist_ok=True, plots=True, verbose=False)
    metrics = {
        "box": {"precision": m.box.mp, "recall": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map},
        "mask": {"precision": m.seg.mp, "recall": m.seg.mr, "mAP50": m.seg.map50, "mAP50-95": m.seg.map},
    }
    names = sorted(p.name for p in TEST_IMG.glob("*.png"))
    print("Step 3: pixel-level scores at conf 0.25 ...")
    metrics["pixel_level_conf_0.25"] = pixel_metrics(model, names)
    metrics["notes"] = {"test_images": len(names), "gt_crack_regions": n_obj, "imgsz": 640,
                        "map_conf": 0.001, "pixel_conf": CONF, "label_min_area_px": MIN_AREA}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    print("Step 4: saving 5 comparison pictures ...")
    pick = [names[i] for i in np.linspace(0, len(names) - 1, 5).astype(int)]
    save_examples(model, pick)
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
