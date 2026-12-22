"""Estimated real-world measurements (mm) from Depth Pro + YOLO.

How: Depth Pro gives the distance from the camera to the surface (metres) and an estimate of the camera's
focal length (pixels). With the pinhole-camera rule
        size on the surface (mm) = size in the picture (px) x distance (mm) / focal length (px)
every pixel size from YOLO can be turned into an ESTIMATED size in millimetres.

These are rough estimates (focal length and distance are both guessed by the AI from one photo),
so they are shown with a +/- range. They are NOT the depth of a crack into the concrete.
Light module: numpy + OpenCV only (no PyTorch), so the web app process can use it.
"""
import json
from pathlib import Path

import cv2
import numpy as np

UNCERTAINTY = 0.30          # +/- 30 % shown as the likely range (Depth Pro focal/distance are both estimates)
VERSION = 1


def _r(v, nd=1):
    return None if v is None else round(float(v), nd)


def estimate(folder, item):
    """Return the measurement dict for one analysed image/frame, or None (no crack / no depth).
    Cached in item{k}_measure.json so old reports get it too (computed the first time they are shown)."""
    if not item.get("depth") or not item["yolo"].get("cracks"):
        return None
    folder = Path(folder)
    if item.get("measure", {}).get("version") == VERSION:
        return item["measure"]
    cache = folder / f"item{item['k']}_measure.json"
    if cache.exists():
        try:
            m = json.loads(cache.read_text(encoding="utf-8"))
            if m.get("version") == VERSION:
                return m
        except Exception:
            pass
    npy = folder / f"item{item['k']}_depth.npy"
    mpng = folder / f"item{item['k']}_mask.png"
    if not npy.exists() or not mpng.exists():
        return None
    depth = np.load(npy).astype(np.float32)
    mask = cv2.imread(str(mpng), cv2.IMREAD_GRAYSCALE) > 0
    if mask.shape != depth.shape:
        mask = cv2.resize(mask.astype(np.uint8), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    focal = float(item["depth"]["run"].get("estimated_focal_length_px") or 0)
    if focal <= 0:
        return None
    h, w = depth.shape
    cam_m = float(np.median(depth))
    mm_px_centre = cam_m * 1000 / focal

    cracks = []
    for n, c in enumerate(item["yolo"]["cracks"], 1):
        x1, y1, x2, y2 = c["bbox_xyxy"]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))
        sub_m = mask[y1:y2 + 1, x1:x2 + 1]
        sub_d = depth[y1:y2 + 1, x1:x2 + 1]
        vals = sub_d[sub_m] if sub_m.any() else sub_d.ravel()
        dist_m = float(np.median(vals)) if vals.size else cam_m
        mmpp = dist_m * 1000 / focal                      # mm per pixel at this crack
        L = (c.get("approx_length_px") or 0) * mmpp
        W = (c.get("approx_mean_width_px") or 0) * mmpp
        cracks.append({"n": n, "location": c["location"], "orientation": c["orientation"],
                       "distance_m": _r(dist_m, 2), "mm_per_px": _r(mmpp, 3),
                       "length_mm": _r(L), "width_mm": _r(W, 2),
                       "width_below_pixel": bool(c.get("approx_mean_width_px") and c["approx_mean_width_px"] < 1.5),
                       "area_mm2": _r(c["area_px"] * mmpp ** 2)})

    s = item["depth"].get("stats", {})
    diff = s.get("median_difference_crack_minus_surface_mm")
    z = s.get("robust_z_score")
    m = {"version": VERSION, "uncertainty": UNCERTAINTY,
         "camera_distance_m": _r(cam_m, 2), "focal_length_px": _r(focal),
         "image_px": [w, h], "mm_per_px": _r(mm_px_centre, 3),
         "view_width_mm": _r(w * mm_px_centre, 0), "view_height_mm": _r(h * mm_px_centre, 0),
         "cracks": cracks,
         "total_length_mm": _r(sum(c["length_mm"] or 0 for c in cracks)),
         "longest_mm": _r(max((c["length_mm"] or 0) for c in cracks)),
         "widest_mm": _r(max((c["width_mm"] or 0) for c in cracks), 2),
         "total_area_mm2": _r(sum(c["area_mm2"] or 0 for c in cracks)),
         "surface_step_mm": diff, "surface_step_z": z,
         "surface_step_meaningful": bool(z is not None and abs(z) >= 2),
         "surface_step_text": s.get("interpretation", "")}
    try:
        cache.write_text(json.dumps(m, indent=1), encoding="utf-8")
    except Exception:
        pass
    return m


def rng(v, unc=UNCERTAINTY, nd=0):
    """'120 mm (85–155)' style range text."""
    if v is None:
        return "—"
    lo, hi = v * (1 - unc), v * (1 + unc)
    f = f"{{:.{nd}f}}"
    return f"{f.format(v)} ({f.format(lo)}–{f.format(hi)})"


def html_panel(m, compact=False):
    """Measurement card HTML (used in the app and in the HTML/PDF report)."""
    if not m:
        return ""
    big = lambda v, unit, label: (f"<div class='mcard'><div class='mval'>{v}<small> {unit}</small></div>"
                                  f"<div class='mlab'>{label}</div></div>")
    step = m["surface_step_mm"]
    step_txt = ("no clear difference (within noise)" if not m["surface_step_meaningful"]
                else ("crack surface looks farther from the camera" if (step or 0) > 0
                      else "crack surface looks closer to the camera"))
    cards = "".join([
        big(f"≈ {m['longest_mm']:.0f}", "mm", "longest crack (estimated length)"),
        big(f"≈ {m['widest_mm']:.1f}", "mm", "widest crack (estimated mean width)"),
        big(f"≈ {m['total_length_mm']:.0f}", "mm", "total crack length"),
        big(f"≈ {m['camera_distance_m']:.2f}", "m", "camera-to-surface distance"),
        big(f"≈ {step:.0f}" if step is not None else "—", "mm", f"surface height difference at crack — {step_txt}"),
        big(f"≈ {m['view_width_mm']:.0f} × {m['view_height_mm']:.0f}", "mm", "area shown in the picture"),
    ])
    rows = "".join(
        f"<tr><td>{c['n']}</td><td>{c['location']}</td><td>{c['orientation']}</td>"
        f"<td><b>{rng(c['length_mm'])}</b></td>"
        f"<td><b>{rng(c['width_mm'], nd=1)}</b>{' *' if c['width_below_pixel'] else ''}</td>"
        f"<td>{rng(c['area_mm2'])}</td><td>{c['distance_m']}</td></tr>" for c in m["cracks"])
    star = any(c["width_below_pixel"] for c in m["cracks"])
    pct = int(m["uncertainty"] * 100)
    return f"""<div class='measure'>
<div class='mhead'>📏 Estimated measurements <span class='mbadge'>estimate ±{pct}%</span></div>
<div class='mgrid'>{cards}</div>
<table class='mtable'><tr><th>#</th><th>Location</th><th>Orientation</th><th>Length mm (likely range)</th>
<th>Mean width mm (range)</th><th>Area mm² (range)</th><th>Distance m</th></tr>{rows}</table>
<div class='mnote'>How: Depth Pro estimated the camera was about <b>{m['camera_distance_m']} m</b> away with a focal length of
about <b>{m['focal_length_px']:.0f} px</b>, so 1 pixel ≈ <b>{m['mm_per_px']} mm</b> on the surface.
Pixel sizes from the crack detector are multiplied by this.{' * Thinner than about 1.5 pixels — the real width is probably smaller than shown.' if star else ''}<br>
⚠️ <b>These are rough estimates</b> (both distance and focal length are guessed from a single photo).
For exact sizes put a ruler or coin in the photo. The <b>depth of the crack into the concrete cannot be measured
from a photo</b> — that needs other tests (for example ultrasonic pulse velocity, impact-echo or a core).</div></div>"""


CSS = """
.measure{border:1px solid #d6e2f5;border-radius:14px;padding:14px 16px;background:linear-gradient(180deg,#f7faff,#fff);margin:10px 0}
.mhead{font-weight:700;font-size:17px;color:#14336b;margin-bottom:10px}
.mbadge{font-size:11px;font-weight:600;background:#fff3d6;color:#8a5a00;border:1px solid #f2c96b;border-radius:10px;padding:2px 8px;margin-left:6px;vertical-align:middle}
.mgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:12px}
.mcard{background:#fff;border:1px solid #e3e9f3;border-radius:10px;padding:10px 12px;box-shadow:0 1px 3px rgba(20,50,110,.06)}
.mval{font-size:22px;font-weight:700;color:#1b4fd8;line-height:1.2}
.mval small{font-size:13px;color:#4a5b78;font-weight:600}
.mlab{font-size:12px;color:#5b667a;margin-top:2px}
.mtable{width:100%;border-collapse:collapse;font-size:13px}
.mtable th{background:#eef3fb;color:#14336b;text-align:left;padding:6px 8px}
.mtable td{border-top:1px solid #e6ebf3;padding:6px 8px;color:#1d2433}
.mnote{font-size:12px;color:#5b667a;margin-top:10px;line-height:1.5}
"""
