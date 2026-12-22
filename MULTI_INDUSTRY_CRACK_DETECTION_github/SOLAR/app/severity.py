"""Rule-based SOLAR severity (None / Low / Medium / High / Critical) from the detected defect boxes.

Idea (thresholds live in app/severity_rules.json, chosen on the VALIDATION split by calibrate_severity.py):
  * every defect class has a normal level and a 'large' level:
      Physical Damage  High   -> Critical   (broken glass / cells: safety + power, needs a qualified person)
      Defective        Medium -> High       (whole panel looks faulty: needs inspection)
      Dusty / Bird Drop / Snow  Low -> Medium  (soiling: cleaning / waiting, not damage)
  * the 'large' level is used when that class covers at least 'large_area_pct' % of the picture
    (union of its boxes);
  * the picture's level = the worst class level. Only 'Non Defective' boxes (or nothing) -> None.
"""
import json
from pathlib import Path

RULES_PATH = Path(__file__).resolve().parent / "severity_rules.json"
LEVEL_ORDER = ["None", "Low", "Medium", "High", "Critical"]


def load_rules():
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def classify(info, rules=None):
    """info = solar_detect info dict. Returns {'level', 'score', 'breakdown', 'explanation', 'advice'}."""
    rules = rules or load_rules()
    if not info.get("defect_count"):
        return {"level": "None", "score": 0, "breakdown": [], "advice": [],
                "explanation": "No defect was detected, so no severity is assigned."}
    rows, level = [], "None"
    for cls, n in info["class_counts"].items():
        spec = rules["classes"][cls]
        area = float(info["class_area_pct"].get(cls, 0.0))
        big = bool(area >= spec["large_area_pct"])
        lv = spec["large_level"] if big else spec["level"]
        rows.append({"class": cls, "count": n, "area_pct": area, "large_area_pct": spec["large_area_pct"],
                     "large": big, "level": lv, "action": spec["action"]})
        if LEVEL_ORDER.index(lv) > LEVEL_ORDER.index(level):
            level = lv
    expl = ("Each defect type has a normal level and a higher level when it covers a large part of the picture "
            "(thresholds chosen on the Validation pictures). The picture gets the worst level.")
    return {"level": level, "score": LEVEL_ORDER.index(level), "breakdown": rows, "explanation": expl,
            "advice": [f"{r['class']}: {r['action']}" for r in sorted(rows, key=lambda r: -LEVEL_ORDER.index(r['level']))]}


def worst(levels):
    return max(levels, key=lambda lv: LEVEL_ORDER.index(lv) if lv in LEVEL_ORDER else 0) if levels else "None"
