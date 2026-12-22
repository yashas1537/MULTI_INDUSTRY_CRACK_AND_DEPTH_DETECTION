r"""Compare several SOLAR models on the SAME test sets with the SAME code as compare_solar2.py.

Usage: .\.venv\Scripts\python.exe pipeline\compare_models.py solar1 solar2 solar3   -> results\compare_solar3\
Each model's confidence: solar1 = 0.15 (app setting, chosen on its own validation earlier); every other model's
confidence is chosen on the solar2/solar3 VALIDATION list (best mean F1), never on a test set.
Decision set (user, 14 Dec 2026): "clean old test (229) + all new test sets" together (553 pictures) - the full
328 old test is shown but not used, because solar1 saw flipped/rotated copies of 99 of those pictures in training.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_solar2 import CONFS, NAMES, ROOT, SIX, draw, fmt, mean, predict_all, read_list, scores  # noqa: E402

SETS = ["test_old", "test_old_clean", "test_new_all", "clean_plus_new", "test_dfs", "test_fault", "test_cracks",
        "test_birddrop"]
LABEL = {"test_old": "Old test, all 328 (NOT fair to solar1's rivals: solar1 saw flipped copies of 99)",
         "test_old_clean": "Old test, CLEAN 229 (fair)", "test_new_all": "All new test sets",
         "clean_plus_new": "DECISION SET: clean old 229 + all new test sets",
         "test_dfs": "New: Detection for defects", "test_fault": "New: Solar Panel Fault Dataset",
         "test_cracks": "New: Solar Panel Cracks", "test_birddrop": "New: Bird Drop Detection"}


def main():
    from ultralytics import YOLO
    names_m = sys.argv[1:] or ["solar1", "solar2", "solar3"]
    out = ROOT / f"results/compare_{names_m[-1]}"
    out.mkdir(parents=True, exist_ok=True)
    ck = {m: ROOT / f"PROJECT/SOLAR_CRACK_AI/checkpoints/{m}/{m}_best.pt" for m in names_m}
    lists = {k: read_list(k) for k in ["test_old", "test_old_clean", "test_new_all", "test_dfs", "test_fault",
                                        "test_cracks", "test_birddrop", "val"]}
    lists["clean_plus_new"] = lists["test_old_clean"] + lists["test_new_all"]
    allp = sorted({p for v in lists.values() for p in v})
    caches, confs = {}, {}
    vnames = [str(p) for p in lists["val"]]
    for m in names_m:
        f = out / f"preds_{m}.json"
        if f.exists():
            caches[m] = json.loads(f.read_text())
        else:
            caches[m] = predict_all(YOLO(str(ck[m])), allp)
            f.write_text(json.dumps(caches[m]))
        if m == "solar1":
            confs[m] = 0.15
        else:
            ch = [(c, mean(scores(caches[m], vnames, c), "F1")) for c in CONFS]
            confs[m] = max(ch, key=lambda t: t[1])[0]
        print(m, "predicted", len(caches[m]), "conf", confs[m], flush=True)
    res = {"conf": confs, "sets": {}}
    md = [f"# {' vs '.join(names_m)} - same test sets, same code", "",
          "Box IoU >= 0.5 per class; AP50 over all confidences; precision P / recall R at each model's confidence: "
          + ", ".join(f"{m} {c}" for m, c in confs.items()) + " (solar1 = app setting; others chosen on Validation).",
          "", "## Summary (mean over the 6 classes)", "",
          "| Test set | Pictures | " + " | ".join(f"{m} mAP50" for m in names_m) + " | best |",
          "|---|---|" + "---|" * len(names_m) + "---|"]
    detail = []
    for s in SETS:
        names = [str(p) for p in lists[s]]
        rows = {m: scores(caches[m], names, confs[m]) for m in names_m}
        res["sets"][s] = {"pictures": len(names), **rows}
        means = {m: mean(rows[m], "AP50") for m in names_m}
        best = max(means, key=means.get)
        md.append(f"| {'**' if s == 'clean_plus_new' else ''}{LABEL[s]}{'**' if s == 'clean_plus_new' else ''} | "
                  f"{len(names)} | " + " | ".join(fmt(means[m]) for m in names_m) + f" | {best} |")
        detail += [f"## {LABEL[s]} ({len(names)} pictures)", "",
                   "| Class | GT boxes | " + " | ".join(f"{m} P / R / AP50" for m in names_m) + " |",
                   "|---|---|" + "---|" * len(names_m)]
        for i, c in enumerate(NAMES):
            if rows[names_m[0]][i]["gt"] == 0:
                continue
            detail.append(f"| {c} | {rows[names_m[0]][i]['gt']} | " + " | ".join(
                f"{fmt(rows[m][i]['P'])} / {fmt(rows[m][i]['R'])} / {fmt(rows[m][i]['AP50'])}" for m in names_m) + " |")
        detail.append("| **Mean** | | " + " | ".join(
            f"{fmt(mean(rows[m], 'P'))} / {fmt(mean(rows[m], 'R'))} / **{fmt(means[m])}**" for m in names_m) + " |")
        detail.append("")
    dec = {m: mean(res["sets"]["clean_plus_new"][m], "AP50") for m in names_m}
    res["decision"] = {"set": "clean_plus_new", "mean_AP50": dec, "best": max(dec, key=dec.get)}
    md += ["", f"**Best on the decision set (clean old 229 + all new): {res['decision']['best']}** "
           f"({', '.join(f'{m} {v:.3f}' for m, v in dec.items())}). The user decides.", ""] + detail
    (out / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    # 6 app test pictures: before | each model
    rows_img = []
    mods = {m: YOLO(str(ck[m])) for m in names_m}
    for f in SIX:
        img = cv2.imread(str(ROOT / "results/app_tests" / f))
        tiles = [draw(img, [], 1, f"before: {f}")]
        for m, mod in mods.items():
            r = mod.predict(img, imgsz=640, conf=confs[m], verbose=False)[0]
            pr = [(int(k), float(c), *map(float, b)) for b, c, k in
                  zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]
            tiles.append(draw(img, pr, confs[m], f"{m} @ {confs[m]}: {len(pr)} boxes"))
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                 for t in tiles]
        rows_img.append(np.hstack(tiles))
        rows_img.append(np.full((8, rows_img[-1].shape[1], 3), 255, np.uint8))
    cv2.imwrite(str(out / f"before_after_6_{'_'.join(names_m)}.jpg"), np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
