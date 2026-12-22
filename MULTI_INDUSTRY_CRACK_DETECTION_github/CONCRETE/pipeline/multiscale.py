r"""Multi-scale crack detection (no training): the SAME YOLO model looks at the photo several ways and the
results are merged. Same file in the STEEL and CONCRETE projects.

Why: the models were trained on 512-px pieces where cracks are thin lines. A wide crack in a whole photo looks
like a dark band and is often missed. A SHRUNK copy makes that crack thin again; TILES of a big photo show thin
cracks at higher detail.

Passes (each one is optional, see DEFAULT / config "multiscale"):
  whole@S      the whole photo at the model's normal input size S (800 px) - the current method
  whole@S/2    the whole photo shrunk (416 px input)  -> wide cracks look thinner
  whole@S/3    the whole photo shrunk more (256 px input)
  tiles        only for big photos (short side >= 1000 px): 2x2 or more overlapping pieces at size S
Extra passes can use a higher confidence than the normal pass (fewer false alarms).
Merging: pixel union; crack instances that overlap (>= 30 % of the smaller one) are joined into one crack.
"""
import cv2
import numpy as np

DEFAULT = {"enabled": False, "shrink": [0.5], "tiles": False, "extra_conf": None}


def _snap(x):
    return max(160, int(round(x / 32)) * 32)


def _predict(model, img, imgsz, conf):
    """One YOLO run -> list of (conf, bool mask at img size)."""
    h, w = img.shape[:2]
    res = model.predict(img, imgsz=imgsz, conf=conf, verbose=False, retina_masks=True)[0]
    out = []
    if res.masks is not None:
        for m, c in zip(res.masks.data.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            m = m > 0.5
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if m.any():
                out.append((float(c), m))
    return out


def tile_boxes(h, w, tile, overlap=0.2):
    step = max(1, int(tile * (1 - overlap)))
    ys = list(range(0, max(1, h - tile) + 1, step)) or [0]
    xs = list(range(0, max(1, w - tile) + 1, step)) or [0]
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    return [(x, y, min(w, x + tile), min(h, y + tile)) for y in ys for x in xs]


def run_passes(model, img, conf_low, shrink=(0.5,), tiles=False):
    """All passes at a LOW confidence (filter later). Returns {pass name: [(conf, mask), ...]}."""
    h, w = img.shape[:2]
    s = int(getattr(model, "crack_imgsz", 640))
    out = {"whole": _predict(model, img, s, conf_low)}
    for f in shrink:
        out[f"shrink{f}"] = _predict(model, img, _snap(s * f), conf_low)
    if tiles and min(h, w) >= 1000:
        tile = int(min(h, w) / 2 * 1.2)
        inst = []
        for x0, y0, x1, y1 in tile_boxes(h, w, tile):
            for c, m in _predict(model, np.ascontiguousarray(img[y0:y1, x0:x1]), s, conf_low):
                full = np.zeros((h, w), bool)
                full[y0:y1, x0:x1] = m
                inst.append((c, full))
        out["tiles"] = inst
    return out


def union_of(passes, conf, extra_conf=None, use=None):
    """Pixel union: 'whole' at conf, every other pass at extra_conf (default = conf)."""
    first = next(iter(passes.values()), [])
    h, w = first[0][1].shape if first else (0, 0)
    u = None
    for name, inst in passes.items():
        if use is not None and name not in use:
            continue
        thr = conf if name == "whole" else (extra_conf if extra_conf is not None else conf)
        for c, m in inst:
            if c >= thr:
                u = m.copy() if u is None else (u | m)
    return u


def merge_instances(inst, min_overlap=0.3):
    """Join overlapping crack pieces from different passes into one crack. inst: [(conf, mask)]."""
    groups = []
    for c, m in sorted(inst, key=lambda t: -t[0]):
        a = int(m.sum())
        for g in groups:
            inter = int((g["mask"] & m).sum())
            if inter >= min_overlap * min(a, g["area"]):
                g["mask"] |= m
                g["area"] = int(g["mask"].sum())
                g["conf"] = max(g["conf"], c)
                break
        else:
            groups.append({"mask": m.copy(), "area": a, "conf": c})
    return [(g["conf"], g["mask"]) for g in groups]


def multiscale_on_image(model, img_bgr, conf, cfg, source=""):
    """Drop-in for common.yolo_on_image: (union mask, info) with the merged cracks described the same way."""
    from common import describe_crack
    h, w = img_bgr.shape[:2]
    shrink = tuple(cfg.get("shrink", [0.5]))
    extra = cfg.get("extra_conf") or conf
    passes = run_passes(model, img_bgr, min(conf, extra), shrink, cfg.get("tiles", False))
    kept, per_pass = [], {}
    for name, inst in passes.items():
        thr = conf if name == "whole" else extra
        sel = [(c, m) for c, m in inst if c >= thr]
        per_pass[name] = len(sel)
        kept += sel
    merged = merge_instances(kept)
    mask = np.zeros((h, w), bool)
    cracks = []
    for c, m in merged:
        mask |= m
        ys, xs = np.nonzero(m)
        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        cracks.append(describe_crack(m, box, c, w, h))
    whole = np.zeros((h, w), bool)
    for c, m in passes["whole"]:
        if c >= conf:
            whole |= m
    info = {"image": str(source), "width": w, "height": h, "confidence_threshold": conf,
            "crack_count": len(cracks), "crack_pixels": int(mask.sum()),
            "crack_area_percent": round(100 * mask.sum() / (h * w), 3), "cracks": cracks,
            "multiscale": {"passes": per_pass, "shrink": list(shrink), "tiles": bool(cfg.get("tiles")),
                           "extra_conf": extra, "pixels_from_normal_pass": int(whole.sum()),
                           "pixels_added_by_extra_passes": int((mask & ~whole).sum())}}
    return mask, info


def gt_width_ratio(gt):
    """Mean crack width of a ground-truth mask (2 x area / perimeter) relative to the image's short side."""
    m = (gt > 0).astype(np.uint8)
    if m.sum() == 0:
        return 0.0
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cnts)
    return float(2 * m.sum() / max(per, 1) / min(m.shape))
