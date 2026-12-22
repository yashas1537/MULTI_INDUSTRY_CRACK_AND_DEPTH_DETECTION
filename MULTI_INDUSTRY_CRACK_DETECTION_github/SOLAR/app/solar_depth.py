"""Depth Pro results for SOLAR pictures (numpy / OpenCV only).

What Depth Pro CAN give on a solar photo: the distance from the camera to the panel surface, and from the
3-D shape of a panel box a rough TILT of the panel relative to the camera. What it CANNOT give: the depth of a
crack in the glass or a cell, the thickness of dust / droppings, or hot spots. This module only shows depth
INSIDE the detected boxes and says honestly when depth is not useful.
"""
import cv2
import numpy as np

WARNING = ("Depth Pro shows the distance from the camera to the panel surface (metres, estimated). It does NOT "
           "measure crack depth, dirt thickness or hot spots. Cell cracks need electroluminescence (EL) imaging; "
           "hot spots need a thermal (infrared) camera.")
NO_DEFECT = "No defect box - depth not used"
USEFUL = {
    "Physical Damage": "Depth cannot see cracks in glass or cells (far thinner than its accuracy). Only the camera "
                       "distance and rough box size are given.",
    "Defective": "Depth gives only camera distance and panel tilt. It cannot show electrical or cell faults.",
    "Dusty": "Dust is a very thin layer - depth shows nothing useful about it.",
    "Bird Drop": "Bird droppings are a very thin layer - depth shows nothing useful about them.",
    "Snow": "Depth is not reliable for snow thickness - only the camera distance is given.",
}


def _blues_lut():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import colormaps
    rgb = (colormaps["Blues"](np.linspace(0.15, 1.0, 256))[:, :3] * 255).astype(np.uint8)
    return rgb[:, ::-1]          # BGR


def _band(img, text, top=True, col=(25, 25, 25)):
    h, w = img.shape[:2]
    fs = max(0.42, w / 1500)
    words, lines, cur = text.split(), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] > w - 16:
            lines.append(cur)
            cur = wd
        else:
            cur = t
    lines.append(cur)
    lh = int(22 * fs / 0.5)
    band = np.full((lh * len(lines) + 8, w, 3), col, np.uint8)
    for i, ln in enumerate(lines):
        cv2.putText(band, ln, (8, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([band, img]) if top else np.vstack([img, band])


def panel_tilt(depth, box, f_px):
    """Fit a plane to the 3-D points of one box. Returns dict with tilt (deg) vs the camera and a reliability flag."""
    x1, y1, x2, y2 = box
    h, w = depth.shape
    ys, xs = np.mgrid[y1:y2:max(1, (y2 - y1) // 60), x1:x2:max(1, (x2 - x1) // 60)]
    z = depth[ys, xs].astype(np.float64).ravel()
    u, v = xs.ravel() - w / 2, ys.ravel() - h / 2
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 50:
        return {"reliable": False, "why": "too few points"}
    P = np.column_stack([u[ok] * z[ok] / f_px, v[ok] * z[ok] / f_px, z[ok]])
    keep = np.ones(len(P), bool)
    for _ in range(2):                                   # fit, drop the 15 % worst points, fit again
        c = P[keep].mean(0)
        n = np.linalg.svd(P[keep] - c)[2][-1]
        r = np.abs((P - c) @ n)
        keep = r <= np.quantile(r, 0.85)
    rms = float(np.sqrt(np.mean(((P[keep] - c) @ n) ** 2)))
    zmed = float(np.median(P[:, 2]))
    n = n if n[2] < 0 else -n                              # normal pointing towards the camera
    tilt = float(np.degrees(np.arccos(min(1.0, abs(n[2])))))
    rel_rms = rms / zmed
    reliable = rel_rms < 0.02 and (x2 - x1) * (y2 - y1) >= 0.04 * w * h
    return {"tilt_vs_camera_deg": round(tilt, 1), "plane_rms_m": round(rms, 4), "relative_rms": round(rel_rms, 4),
            "median_distance_m": round(zmed, 3), "reliable": bool(reliable),
            "why": ("plane fits the panel well" if reliable else
                    "the panel surface is not a clean flat plane in the depth map, or the box is too small")}


def build(folder, it, img, info, depth, f_px):
    """Make itemK_depth.png (depth inside boxes only) + per-box numbers + tilt. Returns a dict for the record."""
    k = it["k"]
    h, w = depth.shape
    boxes = info["defects"] + info.get("healthy", [])
    inside = np.zeros((h, w), bool)
    for d in boxes:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        inside[y1:y2, x1:x2] = True
    rows = []
    for d in info["defects"]:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        reg = depth[y1:y2, x1:x2]
        if reg.size == 0:
            continue
        dist = float(np.median(reg))
        mm_per_px = dist * 1000 / f_px
        rows.append({"n": d["n"], "class": d["class"], "median_distance_m": round(dist, 2),
                     "range_m": [round(float(np.percentile(reg, 5)), 2), round(float(np.percentile(reg, 95)), 2)],
                     "approx_box_cm": [round(d["box_w_px"] * mm_per_px / 10), round(d["box_h_px"] * mm_per_px / 10)],
                     "depth_useful": USEFUL.get(d["class"], "")})
    # tilt from the biggest box (a whole panel box is best)
    tilt = None
    if boxes:
        big = max(boxes, key=lambda d: d["box_w_px"] * d["box_h_px"])
        tilt = panel_tilt(depth, big["bbox_xyxy"], f_px)
        tilt["from_box"] = f"{big['class']}" + (f" #{big['n']}" if big.get("n") else "")
        if (w, h) == (640, 640):
            tilt["reliable"] = False
            tilt["why"] = ("picture is exactly 640×640 - it may be stretched (like the training pictures), "
                           "so angles are distorted")
    # picture: grey photo, depth colours only inside the boxes
    grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = (grey * 0.55 + 255 * 0.45).astype(np.uint8)
    if inside.any():
        lo, hi = np.percentile(depth[inside], [2, 98])
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
        col = _blues_lut()[(norm * 255).astype(np.uint8)]
        out[inside] = col[inside]
        for d in boxes:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            cv2.rectangle(out, (x1, y1), (x2, y2), (40, 40, 40), 1)
        head = f"Depth Pro distance inside boxes only: light = {lo:.2f} m (near), dark = {hi:.2f} m (far)"
    else:
        head = "No boxes - depth not shown"
    out = _band(_band(out, head, top=True), "Warning: " + WARNING, top=False, col=(0, 90, 160))
    cv2.imwrite(str(folder / f"item{k}_depth_boxes.png"), out)
    return {"png": f"item{k}_depth_boxes.png", "boxes": rows, "tilt": tilt,
            "camera_distance_m": round(float(np.median(depth[inside] if inside.any() else depth)), 2),
            "focal_px": f_px}


def no_defect_image(img):
    grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return _band(grey, NO_DEFECT, top=True)


def tilt_text(t):
    if not t:
        return "not estimated"
    if t.get("reliable"):
        return (f"≈ {t['tilt_vs_camera_deg']}° between the panel surface and the camera's view "
                f"(from {t.get('from_box', 'largest box')}; rough estimate)")
    if "tilt_vs_camera_deg" in t:
        return f"not reliable ({t['why']}); raw value {t['tilt_vs_camera_deg']}° - do not use"
    return f"not reliable ({t['why']})"
