"""Rule-based crack severity (Low / Medium / High / Critical) from YOLO numbers.

Thresholds live in app/severity_rules.json so they can be changed without touching code.
Sizes are normalised to a reference image size (short side 512 px, like the training data),
so the same crack gives a similar score in a small or a large photo.
"""
import json
from pathlib import Path

import cv2
import numpy as np

RULES_PATH = Path(__file__).resolve().parent / "severity_rules.json"


def load_rules():
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- skeleton / branching
def skeletonize(mask):
    """Zhang-Suen thinning (vectorised numpy). Returns a 1-pixel-wide skeleton (bool)."""
    img = (mask > 0).astype(np.uint8)
    img = np.pad(img, 1)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p = img
            P2, P3, P4 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:]
            P5, P6, P7 = p[2:, 2:], p[2:, 1:-1], p[2:, :-2]
            P8, P9 = p[1:-1, :-2], p[:-2, :-2]
            nb = [P2, P3, P4, P5, P6, P7, P8, P9]
            B = sum(n.astype(np.int32) for n in nb)
            seq = nb + [P2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int32) for i in range(8))
            c = p[1:-1, 1:-1] == 1
            cond = c & (B >= 2) & (B <= 6) & (A == 1)
            if step == 0:
                cond &= (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                cond &= (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            if cond.any():
                img[1:-1, 1:-1][cond] = 0
                changed = True
    return img[1:-1, 1:-1].astype(bool)


def branch_points(mask, min_branch_px=8):
    """Count junctions in the crack skeleton (places where a crack splits into 3+ arms)."""
    if not mask.any():
        return 0
    # smooth the mask a little so tiny edge bumps do not create fake branches
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    sk = skeletonize(m).astype(np.uint8)
    nbr = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - sk
    junction = (sk == 1) & (nbr >= 3)
    # merge junction pixels that touch each other into one junction
    n, labels = cv2.connectedComponents(cv2.dilate(junction.astype(np.uint8), np.ones((5, 5), np.uint8)))
    if n <= 1:
        return 0
    # ignore junctions whose arms are tiny spurs: remove junctions, count arms >= min_branch_px around each
    arms_img = sk.copy()
    arms_img[cv2.dilate(junction.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
    na, alabels, stats, _ = cv2.connectedComponentsWithStats(arms_img, connectivity=8)
    long_arm = np.zeros(na, bool)
    long_arm[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_branch_px
    count = 0
    for j in range(1, n):
        ring = cv2.dilate((labels == j).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        arms = {int(a) for a in np.unique(alabels[ring]) if a > 0 and long_arm[a]}
        if len(arms) >= 3:
            count += 1
    return count


# ----------------------------------------------------------------------------- metrics + rule
def crack_metrics(mask, yolo, ref_short_side=512):
    h, w = yolo["height"], yolo["width"]
    scale = ref_short_side / min(h, w)
    cracks = yolo["cracks"]
    longest = max((c["approx_length_px"] for c in cracks), default=0.0)
    widest = max((c["approx_mean_width_px"] or 0 for c in cracks), default=0.0)
    if mask is not None and mask.any() and scale < 1.5:
        # resize big images to the reference size before counting branches (faster, consistent)
        small = cv2.resize(mask.astype(np.uint8), (max(1, int(w * scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_NEAREST) if scale < 1 else mask.astype(np.uint8)
        branches = branch_points(small > 0)
    else:
        branches = branch_points(mask) if mask is not None else 0
    return {
        "crack_count": int(yolo["crack_count"]),
        "longest_length_pct": round(100 * longest / float(np.hypot(w, h)), 2),
        "longest_length_px": round(longest, 1),
        "max_width_px": round(widest * scale, 1),
        "total_area_pct": round(float(yolo["crack_area_percent"]), 3),
        "branch_points": int(branches),
    }


def classify(metrics, rules=None):
    """Return {'level', 'score', 'breakdown', 'explanation'} using the thresholds in severity_rules.json."""
    rules = rules or load_rules()
    if metrics["crack_count"] == 0:
        return {"level": "None", "score": 0, "breakdown": [],
                "explanation": "No crack was detected, so no severity is assigned."}
    breakdown, score = [], 0
    for key, spec in rules["metrics"].items():
        val = metrics.get(key, 0)
        pts = 0
        for thr, p in spec["thresholds"]:
            if val >= thr:
                pts = p
        score += pts
        breakdown.append({"metric": key, "label": spec["label"], "value": val, "unit": spec.get("unit", ""),
                          "points": pts, "thresholds": spec["thresholds"]})
    order = [lv["name"] for lv in rules["levels"]]
    level = order[0]
    for lv in rules["levels"]:
        if score >= lv["min_score"]:
            level = lv["name"]
    reasons = []
    for ov in rules.get("overrides", []):
        if metrics.get(ov["metric"], 0) >= ov["gte"] and order.index(ov["min_level"]) > order.index(level):
            level = ov["min_level"]
            reasons.append(ov["reason"])
    expl = (f"Score {score} points from {len(breakdown)} measurements "
            f"(levels: " + ", ".join(f"{lv['name']} ≥ {lv['min_score']}" for lv in rules["levels"]) + ").")
    if reasons:
        expl += " Raised by override: " + "; ".join(reasons) + "."
    return {"level": level, "score": score, "breakdown": breakdown, "explanation": expl}


LEVEL_ORDER = ["None", "Low", "Medium", "High", "Critical"]


def worst(levels):
    return max(levels, key=lambda lv: LEVEL_ORDER.index(lv) if lv in LEVEL_ORDER else 0) if levels else "None"
