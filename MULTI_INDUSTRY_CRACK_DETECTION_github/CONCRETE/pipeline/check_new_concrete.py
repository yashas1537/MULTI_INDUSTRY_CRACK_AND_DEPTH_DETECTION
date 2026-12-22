r"""Check new concrete/pavement datasets (read only): sizes, mask values, crack widths, wide-crack count, duplicates
against our existing concrete data (CrackSeg9k subset + Ozgenel), and preview sheets.

Run (untrusted data -> -I):  .\.venv\Scripts\python.exe -I pipeline\check_new_concrete.py
Writes models_data\new_concrete_check.json and results\new_data_check\*.png
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "models_data/datasets"
OUT = ROOT / "results/new_data_check"
WIDE = 0.02            # mean crack width >= 2 % of the short side = "wide-crack picture" (same rule as before)


def pairs_deepcrack():
    out = []
    for split in ("train", "test"):
        for ip in sorted((DS / f"deepcrack_extract/{split}_img").glob("*")):
            lp = DS / f"deepcrack_extract/{split}_lab/{ip.stem}.png"
            out.append((split, ip, lp))
    return out


def pairs_sut():
    out = []
    gdir = DS / "sutcrack_extract/1-Segmentation/Ground Truth"
    for ip in sorted((DS / "sutcrack_extract/1-Segmentation/Original Image").glob("*")):
        cands = list(gdir.glob(ip.stem + ".*"))
        out.append(("all", ip, cands[0] if cands else gdir / (ip.stem + ".png")))
    return out


def width_stats(m):
    m = m.astype(np.uint8)
    if m.sum() == 0:
        return 0.0, 0.0
    cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cnts)
    w = 2 * m.sum() / max(per, 1)
    # max width: 2 x max distance-transform value
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return float(w), float(2 * dt.max())


def dhash(img, n=16):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    r = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA)
    return np.packbits((r[:, 1:] > r[:, :-1]).flatten())


def ham(a, b):
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


def existing_hashes():
    hs = []
    base = ROOT / "models_data"
    folders = [base / f"yolo_concrete/{s}/images" for s in ("train", "val", "test")]
    folders += [base / f"ozgenel_tiles/{s}/images" for s in ("train", "val", "test")]
    folders += [DS / "ozgenel_extract/rgb"]
    for f in folders:
        for p in sorted(f.glob("*")) if f.exists() else []:
            im = cv2.imread(str(p))
            if im is not None:
                hs.append((f"{f.parent.parent.name}/{f.parent.name}/{p.name}" if f.name == "images" else f"ozgenel_full/{p.name}",
                           dhash(im)))
    return hs


def sheet(items, path, title):
    tiles = []
    for ip, m in items:
        im = cv2.imread(str(ip))
        h, w = im.shape[:2]
        s = 300 / max(h, w)
        im = cv2.resize(im, (int(w * s), int(h * s)))
        mm = cv2.resize(m.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        ov = im.copy()
        ov[mm] = (0, 0, 255)
        pair = np.hstack([im, cv2.addWeighted(im, 0.5, ov, 0.5, 0)])
        canvas = np.full((300, 600, 3), 255, np.uint8)
        canvas[:pair.shape[0], :pair.shape[1]] = pair
        cv2.putText(canvas, ip.name[:40], (5, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(canvas)
    while len(tiles) % 2:
        tiles.append(np.full((300, 600, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    head = np.full((40, 1200, 3), 255, np.uint8)
    cv2.putText(head, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.imwrite(str(path), np.vstack([head] + rows))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old = existing_hashes()
    print("existing pictures hashed:", len(old), flush=True)
    old_arr = np.stack([h for _, h in old])
    report = {}
    for name, pairs in (("deepcrack", pairs_deepcrack()), ("sutcrack", pairs_sut())):
        rows, sizes, vals, problems, new_h = [], {}, set(), [], []
        for split, ip, lp in pairs:
            im = cv2.imread(str(ip))
            lab = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE)
            if im is None or lab is None:
                problems.append(f"unreadable {ip.name}"); continue
            if lab.shape != im.shape[:2]:
                problems.append(f"size mismatch {ip.name} {im.shape[:2]} vs {lab.shape}")
                lab = cv2.resize(lab, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
            vals.update(np.unique(lab).tolist()[:20])
            m = lab > 127
            w, wmax = width_stats(m)
            short = min(im.shape[:2])
            sizes[f"{im.shape[1]}x{im.shape[0]}"] = sizes.get(f"{im.shape[1]}x{im.shape[0]}", 0) + 1
            h = dhash(im)
            d = np.unpackbits(np.bitwise_xor(old_arr, h), axis=1).sum(1)
            k = int(d.argmin())
            rows.append({"split": split, "image": ip.name, "crack_px": int(m.sum()), "mean_width_px": round(w, 2),
                         "max_width_px": round(wmax, 1), "width_ratio": round(w / short, 4),
                         "max_width_ratio": round(wmax / short, 4), "nearest_existing": old[k][0], "nearest_bits": int(d[k])})
            new_h.append((ip.name, h))
        # within-dataset near duplicates
        within = []
        for i in range(len(new_h)):
            for j in range(i + 1, len(new_h)):
                b = ham(new_h[i][1], new_h[j][1])
                if b <= 10:
                    within.append((new_h[i][0], new_h[j][0], b))
        pos = [r for r in rows if r["crack_px"] > 0]
        wr = np.array([r["width_ratio"] for r in pos]) if pos else np.zeros(1)
        wpx = np.array([r["mean_width_px"] for r in pos]) if pos else np.zeros(1)
        wide = [r for r in pos if r["width_ratio"] >= WIDE]
        dup = [r for r in rows if r["nearest_bits"] <= 20]
        report[name] = {"images": len(rows), "with_crack": len(pos), "sizes": sizes, "mask_values_seen": sorted(vals)[:20],
                        "problems": problems[:20], "n_problems": len(problems),
                        "mean_width_px_p10_p50_p90_max": [round(float(x), 1) for x in np.percentile(wpx, [10, 50, 90, 100])],
                        "width_ratio_p10_p50_p90_max": [round(float(x), 4) for x in np.percentile(wr, [10, 50, 90, 100])],
                        "wide_images": len(wide), "near_dup_vs_existing_le20bits": len(dup),
                        "closest_to_existing": sorted(rows, key=lambda r: r["nearest_bits"])[:5],
                        "within_dataset_near_dups_le10bits": within[:30], "n_within_dups": len(within),
                        "rows": rows}
        print(name, {k: v for k, v in report[name].items() if k not in ("rows", "closest_to_existing", "within_dataset_near_dups_le10bits")}, flush=True)
        widest = sorted(pos, key=lambda r: -r["width_ratio"])[:6]
        thin = sorted(pos, key=lambda r: r["width_ratio"])[len(pos) // 2: len(pos) // 2 + 2]
        lookup = {ip.name: (ip, lp) for _, ip, lp in pairs}
        items = [(lookup[r["image"]][0], cv2.imread(str(lookup[r["image"]][1]), 0) > 127) for r in widest + thin]
        sheet(items, OUT / f"{name}_widest_and_typical.png", f"{name}: 6 widest cracks + 2 typical (left photo, right label in red)")
    (ROOT / "models_data/new_concrete_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    # big_crack_examples sheet (no labels)
    ex = sorted((ROOT.parent / "big_crack_examples/concrete").glob("*"))
    tiles = []
    for p in ex:
        im = cv2.imread(str(p))
        if im is None:
            print("cannot read", p.name); continue
        print("example", p.name, im.shape[:2])
        s = 400 / max(im.shape[:2])
        im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)))
        c = np.full((400, 400, 3), 255, np.uint8)
        c[:im.shape[0], :im.shape[1]] = im
        tiles.append(c)
    if tiles:
        while len(tiles) % 3:
            tiles.append(np.full((400, 400, 3), 255, np.uint8))
        cv2.imwrite(str(OUT / "big_crack_examples_concrete.png"),
                    np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


if __name__ == "__main__":
    main()
