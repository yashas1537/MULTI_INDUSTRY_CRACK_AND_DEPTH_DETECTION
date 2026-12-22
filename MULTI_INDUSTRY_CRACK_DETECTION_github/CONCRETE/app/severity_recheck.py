r"""Re-check the CONCRETE severity rules after a model change: old vs new model, Validation (decides) + Test (only measured).

Run:  .\.venv\Scripts\python.exe app\severity_recheck.py OLD.pt NEW.pt
Pictures = the same as calibrate_severity.py: models_data\yolo_concrete\<split> (CrackSeg9k walls) +
models_data\ozgenel_tiles\<split> (Ozgenel photos). Uses the app's confidence (config.json), plain detection
(the concrete app has the quick fix OFF since concrete4). Rules are NOT changed by this script.
Writes results\app\severity_recheck.md + .json
"""
import collections
import json
import sys
from pathlib import Path

import cv2

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent / "pipeline"))
sys.path.insert(0, str(APP))
from common import ROOT, free_gpu, load_yolo, yolo_on_image  # noqa: E402
from severity import classify, crack_metrics, load_rules  # noqa: E402

LEVELS = ["None", "Low", "Medium", "High", "Critical"]
SPLITS = {"Validation": "val", "Test": "test"}
FOLDERS = ("yolo_concrete", "ozgenel_tiles")


def levels_for(ckpt, conf, rules):
    model = load_yolo(ckpt)
    out = {}
    for split, s in SPLITS.items():
        out[split] = {}
        for f in FOLDERS:
            for p in sorted((ROOT / "models_data" / f / s / "images").glob("*.*")):
                mask, info = yolo_on_image(model, cv2.imread(str(p)), conf=conf, source=p.name)
                out[split][f"{f}/{p.name}"] = classify(crack_metrics(mask, info), rules)["level"]
    del model
    free_gpu()
    return out


def main():
    old, new = Path(sys.argv[1]), Path(sys.argv[2])
    rules = load_rules()
    conf = float(json.loads((APP / "config.json").read_text(encoding="utf-8"))["yolo_confidence"])
    a, b = levels_for(old, conf, rules), levels_for(new, conf, rules)
    res = {"old": str(old), "new": str(new), "confidence": conf, "rules_version": rules.get("version"), "splits": {}}
    L = ["# Concrete severity re-check after model change", "", f"Old `{old.name}` vs new `{new.name}`, confidence {conf}, "
         f"rules v{rules.get('version')} (unchanged). Validation decides; Test is only measured.", ""]
    idx = {lv: i for i, lv in enumerate(LEVELS)}
    for split in SPLITS:
        names = sorted(a[split])
        ca, cb = collections.Counter(a[split].values()), collections.Counter(b[split].values())
        n = len(names)
        same = sum(a[split][k] == b[split][k] for k in names)
        off2 = sum(abs(idx[a[split][k]] - idx[b[split][k]]) >= 2 for k in names)
        shares = {lv: (round(100 * ca[lv] / n, 1), round(100 * cb[lv] / n, 1)) for lv in LEVELS}
        res["splits"][split] = {"images": n, "same_level_pct": round(100 * same / n, 1), "two_or_more_levels_apart": off2,
                                "shares_old_new_pct": shares, "max_share_change_pts": max(abs(x - y) for x, y in shares.values())}
        L += [f"## {split} ({n} images)", "", "| Level | old model | new model |", "|---|---|---|"]
        L += [f"| {lv} | {shares[lv][0]} % | {shares[lv][1]} % |" for lv in LEVELS]
        L += ["", f"Same level for {round(100 * same / n, 1)} % of images; {off2} images differ by 2+ levels; "
              f"largest share change {res['splits'][split]['max_share_change_pts']:.1f} points.", ""]
    (ROOT / "results/app").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/app/severity_recheck.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (ROOT / "results/app/severity_recheck.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
