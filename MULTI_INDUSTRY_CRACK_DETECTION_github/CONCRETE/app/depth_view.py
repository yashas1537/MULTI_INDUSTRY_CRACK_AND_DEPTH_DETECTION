r"""Crack-only depth views from Apple Depth Pro (same file in the STEEL and CONCRETE apps).

Depth Pro gives the distance from the camera to the visible surface for every pixel. This module shows that
distance ONLY on the crack pixels found by YOLO, and adds:
  1. crack-only depth image  - photo in light grey, crack pixels coloured by distance, colour bar, outline per crack
  2. zoomed crack views      - Depth Pro run again on a crop around each big crack (sharper detail). Depth Pro cannot
                               know the real size of a crop, so its overall distance for a crop is wrong (often 3-7x
                               too far); the crop result is therefore SCALED to the full-photo distance. It is kept
                               only if its surface has the same shape as the full photo (correlation r >= 0.5) AND
                               the surface next to the crack is smoother (less noise). Otherwise the full photo is kept.
  3. relative depth          - per crack: crack pixels vs a thin ring of surface right next to it. A flat plane is
                               fitted to the ring (removes camera tilt); the median distance of the crack pixels from
                               that plane is the "camera-distance difference" in mm. Noise = robust spread of the ring
                               around the plane; |difference| < 2 x noise is reported as "within the noise".
  4. cross-section graph     - biggest crack: distance along a short line across the crack (surface - crack - surface)
Every picture carries the warning below. Nothing here changes the YOLO models or the Depth Pro weights.
"""
import json
from pathlib import Path

import cv2
import numpy as np

WARNING = ("Depth Pro estimates camera-to-surface distance. It does NOT measure how deep the crack goes inside the "
           "material. Real crack depth needs an ultrasonic test.")
NO_CRACK = "No crack - no crack depth view"
GAP_PX = 2              # pixels left out between the crack and its surface ring (mask edges are not exact)
MIN_AGREEMENT = 0.5     # zoomed surface must have the same shape as the full photo (correlation r >= 0.5)
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, INK, GREY = (255, 255, 255), (40, 40, 40), (110, 110, 110)


# ----------------------------------------------------------------------------- small drawing helpers
def _wrap(text, width, scale, thick):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if cv2.getTextSize(t, FONT, scale, thick)[0][0] <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def _strip(text, width, scale, bg=WHITE, fg=INK, bold=False):
    """A full-width band with wrapped text."""
    thick = max(1, int(round(scale * (2.2 if bold else 1.6))))
    pad = int(10 * max(scale, 0.5))
    lines = _wrap(text, width - 2 * pad, scale, thick)
    lh = cv2.getTextSize("Ag", FONT, scale, thick)[0][1] + int(9 * max(scale, 0.5))
    band = np.full((pad * 2 + lh * len(lines), width, 3), bg, np.uint8)
    for i, ln in enumerate(lines):
        cv2.putText(band, ln, (pad, pad + lh * (i + 1) - int(5 * max(scale, 0.5))), FONT, scale, fg, thick, cv2.LINE_AA)
    return band


def warning_strip(width, scale=None):
    scale = scale or float(np.clip(width / 1500, 0.45, 1.1))
    return _strip("WARNING: " + WARNING, width, scale, bg=(214, 244, 255), fg=(20, 40, 90), bold=True)


def add_warning(img_bgr):
    """Append the depth warning under any depth picture."""
    return np.vstack([img_bgr, warning_strip(img_bgr.shape[1])])


def _vstack(parts, bg=WHITE):
    w = max(p.shape[1] for p in parts)
    out = []
    for p in parts:
        if p.shape[1] < w:
            p = np.hstack([p, np.full((p.shape[0], w - p.shape[1], 3), bg, np.uint8)])
        out.append(p)
    return np.vstack(out)


def _hstack(parts, gap=8, bg=WHITE):
    h = max(p.shape[0] for p in parts)
    out = []
    for i, p in enumerate(parts):
        if p.shape[0] < h:
            p = np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), bg, np.uint8)])
        out.append(p)
        if i < len(parts) - 1:
            out.append(np.full((h, gap, 3), bg, np.uint8))
    return np.hstack(out)


def _colour_bar(height, lo, hi, scale):
    """Vertical colour bar: top = far (larger distance), bottom = near."""
    thick = max(1, int(round(scale * 1.6)))
    bar_w = max(16, int(height * 0.045))
    labels = [f"{hi:.3f} m far", f"{(lo + hi) / 2:.3f} m", f"{lo:.3f} m near"]
    tw = max(cv2.getTextSize(t, FONT, scale, thick)[0][0] for t in labels)
    panel = np.full((height, bar_w + tw + 30, 3), WHITE, np.uint8)
    top, bot = int(height * 0.08), int(height * 0.92)
    grad = np.linspace(255, 0, bot - top).astype(np.uint8)[:, None]
    bar = cv2.applyColorMap(np.repeat(grad, bar_w, 1), cv2.COLORMAP_VIRIDIS)
    panel[top:bot, 8:8 + bar_w] = bar
    cv2.rectangle(panel, (8, top), (8 + bar_w - 1, bot - 1), INK, 1)
    th = cv2.getTextSize("A", FONT, scale, thick)[0][1]
    for t, y in zip(labels, (top + th, (top + bot) // 2 + th // 2, bot)):
        cv2.putText(panel, t, (bar_w + 16, int(np.clip(y, th + 2, height - 3))), FONT, scale, INK, thick,
                    cv2.LINE_AA)
    cv2.putText(panel, f"range {1000 * (hi - lo):.1f} mm", (8, max(th + 2, top - 8)), FONT, scale * 0.8, GREY,
                thick, cv2.LINE_AA)
    return panel


def _range(values):
    lo, hi = (float(v) for v in np.percentile(values, [2, 98]))
    if hi - lo < 0.002:                      # less than 2 mm spread: do not stretch noise over the whole scale
        mid = (lo + hi) / 2
        lo, hi = mid - 0.001, mid + 0.001
    return lo, hi


def _paint(img_bgr, mask, depth, lo, hi, outlines, thick):
    """Light-grey photo; ONLY crack pixels coloured by distance; thin black outline around each crack."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    out = cv2.cvtColor((0.5 * g + 0.5 * 235).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if mask.any():
        norm = np.clip((depth - lo) / max(hi - lo, 1e-9), 0, 1)
        col = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        out[mask] = col[mask]
    for m in outlines:
        if m.any():
            grown = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1 + thick)
            cnts, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cnts, -1, (0, 0, 0), thick, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------- measurements
def instance_masks(mask, cracks):
    """Per YOLO crack: the crack pixels inside that crack's box (+2 px)."""
    h, w = mask.shape
    out = []
    for c in cracks:
        x1, y1, x2, y2 = c["bbox_xyxy"]
        m = np.zeros_like(mask)
        ys, ye = max(0, int(y1) - 2), min(h, int(y2) + 3)
        xs, xe = max(0, int(x1) - 2), min(w, int(x2) + 3)
        m[ys:ye, xs:xe] = mask[ys:ye, xs:xe]
        out.append(m)
    return out


def ring_mask(inst, all_mask, width_px):
    """Thin ring of surface next to one crack (not touching any crack)."""
    t = int(np.clip(round(1.5 * (width_px or 4)), 6, 20))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (GAP_PX + t) + 1,) * 2)
    k_gap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GAP_PX + 1,) * 2)
    outer = cv2.dilate(inst.astype(np.uint8), k_out) > 0
    near_any = cv2.dilate(all_mask.astype(np.uint8), k_gap) > 0
    return outer & ~near_any, t


def _plane(depth, ring):
    ys, xs = np.nonzero(ring)
    if len(xs) < 12:
        return None
    a = np.column_stack([xs, ys, np.ones_like(xs)]).astype(np.float64)
    coef, *_ = np.linalg.lstsq(a, depth[ring].astype(np.float64), rcond=None)
    return coef


def relative_depth(depth, inst, ring):
    """Crack pixels vs the plane fitted to the ring around them. Distances in metres in, mm out."""
    coef = _plane(depth, ring)
    if coef is None or inst.sum() < 3:
        return None
    ys, xs = np.nonzero(ring)
    res_ring = depth[ring] - (coef[0] * xs + coef[1] * ys + coef[2])
    noise = 1.4826 * float(np.median(np.abs(res_ring - np.median(res_ring))))
    ys, xs = np.nonzero(inst)
    res_crack = depth[inst] - (coef[0] * xs + coef[1] * ys + coef[2])
    diff = float(np.median(res_crack))
    z = diff / noise if noise > 1e-9 else None
    if z is None or abs(z) < 2:
        meaning = "within the noise - no clear difference"
    elif diff > 0:
        meaning = "crack area looks FARTHER from the camera than the surface next to it"
    else:
        meaning = "crack area looks CLOSER to the camera than the surface next to it"
    return {"difference_mm": round(1000 * diff, 2), "surface_noise_mm": round(1000 * noise, 2),
            "z": round(z, 2) if z is not None else None, "meaning": meaning,
            "crack_median_m": round(float(np.median(depth[inst])), 4),
            "surface_median_m": round(float(np.median(depth[ring])), 4),
            "crack_pixels": int(inst.sum()), "ring_pixels": int(ring.sum())}


def zoom_box(c, shape, extra=0):
    """Crop box around one crack with a small margin (at least 192 px, never outside the photo)."""
    h, w = shape
    x1, y1, x2, y2 = c["bbox_xyxy"]
    bw, bh = x2 - x1, y2 - y1
    margin = max(24, 0.3 * max(bw, bh), extra)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = max(bw / 2 + margin, 96), max(bh / 2 + margin, 96)
    x0, x1_ = int(max(0, cx - hw)), int(min(w, cx + hw))
    y0, y1_ = int(max(0, cy - hh)), int(min(h, cy + hh))
    return x0, y0, x1_, y1_


def plan_zooms(img_shape, cracks, max_n):
    """Which cracks get a zoomed Depth Pro run: the biggest ones, if the crop is clearly smaller than the photo."""
    out = []
    order = sorted(range(len(cracks)), key=lambda i: -cracks[i]["area_px"])
    for i in order[:max(0, max_n)]:
        x0, y0, x1, y1 = zoom_box(cracks[i], img_shape, extra=_profile_half_len(cracks[i]) + 6)
        if (x1 - x0) * (y1 - y0) <= 0.6 * img_shape[0] * img_shape[1]:
            out.append((i, (x0, y0, x1, y1)))
    return out


def _profile_half_len(c):
    return int(np.clip(4 * (c.get("approx_mean_width_px") or 4) + 20, 30, 150))


def compare_zoom(full_depth, crop_depth, box, inst, ring, all_mask):
    """Scale the zoomed result to the full photo, then keep the more consistent one (see module text)."""
    x0, y0, x1, y1 = box
    sl = (slice(y0, y1), slice(x0, x1))
    surface = ~(cv2.dilate(all_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)[sl]
    if surface.sum() < 50:
        surface = np.ones_like(surface)
    f_med = float(np.median(full_depth[sl][surface]))
    z_med = float(np.median(crop_depth[surface]))
    scale = f_med / z_med if z_med > 1e-6 else float("nan")
    aligned = crop_depth * scale
    rel_full = relative_depth(full_depth[sl], inst[sl], ring[sl])
    rel_zoom = relative_depth(aligned, inst[sl], ring[sl])
    a, b = full_depth[sl][surface].astype(np.float64), crop_depth[surface].astype(np.float64)
    if len(a) > 20000:
        idx = np.random.default_rng(0).choice(len(a), 20000, replace=False)
        a, b = a[idx], b[idx]
    agree = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    if rel_zoom is None or rel_full is None:
        keep, why = "full photo", "not enough surface next to the crack in the zoomed view"
    elif not np.isfinite(agree) or agree < MIN_AGREEMENT:
        keep, why = "full photo", (f"zoomed surface shape does not match the full photo "
                                   f"(agreement r = {agree:.2f}, needs {MIN_AGREEMENT})")
    elif rel_zoom["surface_noise_mm"] < rel_full["surface_noise_mm"]:
        keep, why = "zoomed", (f"same surface shape as the full photo (r = {agree:.2f}) and smoother surface next to "
                               f"the crack ({rel_zoom['surface_noise_mm']} vs {rel_full['surface_noise_mm']} mm noise)")
    else:
        keep, why = "full photo", (f"zoomed shape agrees (r = {agree:.2f}) but the full photo has the smoother surface "
                                   f"next to the crack ({rel_full['surface_noise_mm']} vs "
                                   f"{rel_zoom['surface_noise_mm']} mm noise)")
    return aligned, {"box_xyxy": [x0, y0, x1, y1], "scale_to_full": round(scale, 4) if np.isfinite(scale) else None,
                     "shape_agreement_r": round(agree, 3) if np.isfinite(agree) else None,
                     "full": rel_full, "zoomed": rel_zoom, "kept": keep, "why": why}


# ----------------------------------------------------------------------------- pictures
def crack_only_image(img_bgr, mask, depth, insts):
    h, w = mask.shape
    scale = float(np.clip(max(h, w) / 1400, 0.45, 1.3))
    thick = max(1, int(round(max(h, w) / 900)))
    lo, hi = _range(depth[mask])
    pic = _paint(img_bgr, mask, depth, lo, hi, [mask], thick)    # outline follows the real crack shapes
    tt = max(1, int(round(scale * 1.8)))
    for n, m in enumerate(insts, 1):
        ys, xs = np.nonzero(m)
        if len(xs):
            top = int(np.argmin(ys))                         # label just above the crack's top pixel
            x, y = int(min(xs[top], w - 40 * scale)), int(max(ys[top] - 6, 20 * scale))
            (tw, th), _ = cv2.getTextSize(f"#{n}", FONT, scale, tt)
            cv2.rectangle(pic, (x - 2, y - th - 4), (x + tw + 2, y + 4), WHITE, -1)
            cv2.putText(pic, f"#{n}", (x, y), FONT, scale, INK, tt, cv2.LINE_AA)
    body = _hstack([pic, _colour_bar(h, lo, hi, scale * 0.8)], gap=0)
    title = _strip("Crack-only depth: Depth Pro camera distance shown ONLY on the crack pixels (black outline = crack, "
                   "#n = crack number in the table). Rest of the photo in grey.", body.shape[1], scale * 0.85, bold=True)
    return add_warning(np.vstack([title, body])), (lo, hi)


def _tile(img, height=300, max_w=420):
    h, w = img.shape[:2]
    s = height / h
    if w * s > max_w:
        s = max_w / w
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_NEAREST)


def zoom_panel(img_bgr, mask, full_depth, zooms):
    """zooms: list of (crack number, inst mask, compare-dict, aligned crop depth)."""
    rows = []
    for n, inst, cmp_, crop in zooms:
        x0, y0, x1, y1 = cmp_["box_xyxy"]
        sl = (slice(y0, y1), slice(x0, x1))
        m = mask[sl]
        vals = np.concatenate([full_depth[sl][m], crop[m]]) if m.any() else crop.ravel()
        lo, hi = _range(vals)
        photo = img_bgr[sl].copy()
        # red outline = the crack shape(s) this crack belongs to (connected pieces touching this crack's pixels)
        nlab, lab = cv2.connectedComponents(m.astype(np.uint8))
        keep = np.isin(lab, np.unique(lab[inst[sl]])) & m
        cnts, _ = cv2.findContours(cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(photo, cnts, -1, (0, 0, 255), 1, cv2.LINE_AA)
        a = _paint(img_bgr[sl], m, full_depth[sl], lo, hi, [m], 1)
        b = _paint(img_bgr[sl], m, crop, lo, hi, [m], 1)
        tiles = []
        for im, cap in ((photo, "photo (crack outlined red)"), (a, "full-photo depth"), (b, "zoomed depth")):
            t = _tile(im)
            tiles.append(np.vstack([_strip(cap, max(t.shape[1], 160), 0.5, bold=True), t]))
        if cmp_["kept"] == "zoomed":
            tiles[2] = cv2.copyMakeBorder(tiles[2], 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(60, 160, 60))
        else:
            tiles[1] = cv2.copyMakeBorder(tiles[1], 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(60, 160, 60))
        body = _hstack(tiles + [_colour_bar(tiles[0].shape[0], lo, hi, 0.45)])

        def fmt(r):
            return "n/a" if not r else f"{r['difference_mm']:+.1f} mm (noise {r['surface_noise_mm']:.1f} mm)"
        text = (f"Crack #{n}: camera-distance difference crack vs surface next to it - full photo {fmt(cmp_['full'])}, "
                f"zoomed {fmt(cmp_['zoomed'])}. KEPT (green frame): {cmp_['kept']} - {cmp_['why']}."
                + (f" (Zoomed distances were scaled x{cmp_['scale_to_full']:.2f} to match the full photo.)"
                   if cmp_.get("scale_to_full") else ""))
        rows.append(np.vstack([_strip(f"Zoomed view - crack #{n}", body.shape[1], 0.6, bold=True), body,
                               _strip(text, body.shape[1], 0.45)]))
        rows.append(np.full((10, 10, 3), WHITE, np.uint8))
    return add_warning(_vstack(rows))


def cross_section(img_bgr, mask, depth, inst, c, offset=(0, 0), focal_px=None):
    """Depth along a short line across the crack (surface - crack - surface). depth may be a crop at offset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ox, oy = offset
    hd, wd = depth.shape
    ys, xs = np.nonzero(inst)
    cx, cy = xs.mean(), ys.mean()
    k = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
    px, py = float(xs[k]), float(ys[k])
    width = c.get("approx_mean_width_px") or 4
    r = max(15.0, 3 * width)
    near = (xs - px) ** 2 + (ys - py) ** 2 <= r * r
    pts = np.column_stack([xs[near], ys[near]]).astype(np.float64)
    if len(pts) >= 5:
        evals, evecs = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
        d = evecs[:, -1]
    else:
        d = np.array([1.0, 0.0])
    nrm = np.array([-d[1], d[0]])
    half = _profile_half_len(c)
    t = np.arange(-half, half + 1, dtype=np.float64)
    gx, gy = px + t * nrm[0] - ox, py + t * nrm[1] - oy          # in depth-map coordinates
    ok = (gx >= 0) & (gx <= wd - 1) & (gy >= 0) & (gy <= hd - 1)
    t, gx, gy = t[ok], gx[ok], gy[ok]
    if len(t) < 10:
        return None, None
    prof = cv2.remap(depth.astype(np.float32), gx.astype(np.float32)[None], gy.astype(np.float32)[None],
                     cv2.INTER_LINEAR)[0]
    on_crack = mask[np.clip(np.round(gy + oy).astype(int), 0, mask.shape[0] - 1),
                    np.clip(np.round(gx + ox).astype(int), 0, mask.shape[1] - 1)]
    surf = ~on_crack & (np.abs(t) > width / 2 + GAP_PX + 1)
    if surf.sum() < 5:
        return None, None
    base = float(np.median(prof[surf]))
    # remove the camera tilt: straight line fitted to the surface points on both sides of the crack
    left, right = surf & (t < 0), surf & (t > 0)
    if left.sum() >= 3 and right.sum() >= 3:
        slope, icpt = np.polyfit(t[surf], prof[surf], 1)
        trend = slope * t + icpt
        tilt_removed = True
    else:
        trend, tilt_removed = np.full_like(prof, base), False
    rel = (prof - trend) * 1000
    mm_px = (base * 1000 / focal_px) if focal_px else None

    # left: small photo crop with the line; right: the graph
    x0, x1 = int(max(0, px - half - 20)), int(min(img_bgr.shape[1], px + half + 21))
    y0, y1 = int(max(0, py - half - 20)), int(min(img_bgr.shape[0], py + half + 21))
    crop = img_bgr[y0:y1, x0:x1].copy()
    a = (int(px + t[0] * nrm[0] - x0), int(py + t[0] * nrm[1] - y0))
    b = (int(px + t[-1] * nrm[0] - x0), int(py + t[-1] * nrm[1] - y0))
    cv2.line(crop, a, b, (0, 200, 255), 2, cv2.LINE_AA)
    cv2.circle(crop, a, 4, (255, 255, 255), -1)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=110, gridspec_kw={"width_ratios": [1, 2.4]})
    ax0.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    ax0.set_title("line across the crack\n(white dot = start)", fontsize=9)
    ax0.axis("off")
    ax1.plot(t - t[0], rel, color="#1f5fa8", lw=1.8)
    for i in np.nonzero(on_crack)[0]:
        ax1.axvspan(t[i] - t[0] - 0.5, t[i] - t[0] + 0.5, color="#f47230", alpha=0.25, lw=0)
    ax1.axhline(0, color="#888", lw=0.8, ls="--")
    ax1.invert_yaxis()
    ax1.set_xlabel("distance along the line (px)" + (f"   -   1 px = about {mm_px:.2f} mm (rough)" if mm_px else ""),
                   fontsize=9)
    ax1.set_ylabel("camera-distance difference (mm)\nvs the surface" + (" (tilt removed)" if tilt_removed else "")
                   + "; down = farther", fontsize=8.5)
    ax1.set_title(f"Cross-section of crack #{c.get('n', '?')}: surface - crack (orange band) - surface", fontsize=10)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    info = {"crack": c.get("n"), "half_length_px": half, "points": int(len(t)),
            "crack_points": int(on_crack.sum()), "surface_median_m": round(base, 4), "tilt_removed": tilt_removed,
            "min_mm": round(float(rel.min()), 2), "max_mm": round(float(rel.max()), 2),
            "crack_median_mm": round(float(np.median(rel[on_crack])), 2) if on_crack.any() else None,
            "mm_per_px": round(mm_px, 3) if mm_px else None}
    return add_warning(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), info


def no_crack_image(img_bgr):
    h, w = img_bgr.shape[:2]
    g = cv2.cvtColor(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    g = (0.5 * g + 0.5 * 235).astype(np.uint8)
    scale = float(np.clip(w / 900, 0.6, 2.0))
    band = _strip(NO_CRACK, w, scale, bg=(245, 245, 245), bold=True)
    y = (h - band.shape[0]) // 2
    if y >= 0:
        g[y:y + band.shape[0]] = band
        return g
    return np.vstack([g, band])


# ----------------------------------------------------------------------------- one item (image / video frame)
def build(folder, it, img_bgr, mask, full_depth, focal_px, zoom_runs):
    """Make all crack-only depth pictures + numbers for one item. zoom_runs: {crack index: (box, crop depth)}.
    Returns the dict stored as item['depth_view'] (pictures saved in the report folder)."""
    folder = Path(folder)
    k = it["k"]
    cracks = [dict(c, n=n) for n, c in enumerate(it["yolo"]["cracks"], 1)]
    insts = instance_masks(mask, cracks)
    out = {"warning": WARNING, "method": "crack pixels vs plane fitted to a thin surface ring (tilt removed)",
           "cracks": []}
    pic, (lo, hi) = crack_only_image(img_bgr, mask, full_depth, insts)
    cv2.imwrite(str(folder / f"item{k}_depth_cracks.png"), pic)
    out["crack_only_png"] = f"item{k}_depth_cracks.png"
    out["colour_range_m"] = [round(lo, 4), round(hi, 4)]

    zooms, chosen_src = [], {}
    for i, c in enumerate(cracks):
        ring, t = ring_mask(insts[i], mask, c.get("approx_mean_width_px"))
        rel = relative_depth(full_depth, insts[i], ring)
        row = {"n": c["n"], "source": "full photo", "ring_px": t, **(rel or {"meaning": "not enough surface next to it"})}
        if i in zoom_runs:
            box, crop = zoom_runs[i]
            aligned, cmp_ = compare_zoom(full_depth, crop, box, insts[i], ring, mask)
            zooms.append((c["n"], insts[i], cmp_, aligned))
            row["zoom"] = {kk: cmp_[kk] for kk in ("box_xyxy", "scale_to_full", "kept", "why")}
            row["zoom"]["full_difference_mm"] = (cmp_["full"] or {}).get("difference_mm")
            row["zoom"]["zoomed_difference_mm"] = (cmp_["zoomed"] or {}).get("difference_mm")
            if cmp_["kept"] == "zoomed" and cmp_["zoomed"]:
                row.update(cmp_["zoomed"])
                row["source"] = "zoomed"
                chosen_src[i] = (aligned, (box[0], box[1]))
        out["cracks"].append(row)

    if zooms:
        cv2.imwrite(str(folder / f"item{k}_depth_zoom.png"), zoom_panel(img_bgr, mask, full_depth, zooms))
        out["zoom_png"] = f"item{k}_depth_zoom.png"

    big = max(range(len(cracks)), key=lambda i: cracks[i]["area_px"]) if cracks else None
    if big is not None and insts[big].any():
        dmap, off = chosen_src.get(big, (full_depth, (0, 0)))
        prof, pinfo = cross_section(img_bgr, mask, dmap, insts[big], cracks[big], off, focal_px)
        if prof is None and off != (0, 0):          # line left the zoomed crop -> use the full photo
            prof, pinfo = cross_section(img_bgr, mask, full_depth, insts[big], cracks[big], (0, 0), focal_px)
            off = (0, 0)
        if prof is not None:
            cv2.imwrite(str(folder / f"item{k}_depth_profile.png"), prof)
            out["profile_png"] = f"item{k}_depth_profile.png"
            out["profile"] = {**pinfo, "source": "zoomed" if off != (0, 0) else "full photo"}
    (folder / f"item{k}_depth_view.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def table_text(row):
    """Short text for the crack table."""
    if not row or row.get("difference_mm") is None:
        return "—"
    s = f"{row['difference_mm']:+.1f}"
    s += " (within noise)" if (row.get("z") is None or abs(row["z"]) < 2) else (" (farther)" if row["difference_mm"] > 0 else " (closer)")
    return s + (" [zoom]" if row.get("source") == "zoomed" else "")
