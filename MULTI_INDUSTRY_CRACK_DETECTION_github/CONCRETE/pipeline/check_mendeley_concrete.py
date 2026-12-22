r"""Check DamSegment, RC1841 and MDMCS (HRCDS) - read only. Counts classes, crack widths (crack class only),
spalling labels, duplicates vs ALL existing concrete data and within/between the new sets; makes an example sheet.

Run (untrusted data -> -I):  .\.venv\Scripts\python.exe -I pipeline\check_mendeley_concrete.py
Writes models_data\mendeley_check.json and results\new_data_check\mendeley_examples.png
"""
import collections
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "models_data/datasets"
OUT = ROOT / "results/new_data_check"
WIDE = 0.02
CRACK = {"damsegment": {0}, "rc1841": {"Microcrack", "Structural crack"}, "mdmcs": {"crack"}}
SPALL = {"damsegment": {1}, "rc1841": {"Minor spalling", "Moderate spalling", "Major spalling"}, "mdmcs": {"spalling"}}


def poly_mask(shape, polys):
    m = np.zeros(shape, np.uint8)
    for p in polys:
        p = np.asarray(p, float).reshape(-1, 2)
        if len(p) >= 3:
            cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255)
        elif len(p) == 2:
            cv2.line(m, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), 255, 2)
    return m


def items():
    """(dataset, subset, image path, [(label, polygon)])"""
    out = []
    for sub in ("Easy", "Medium", "Hard"):
        d = DS / "damsegment_extract/Damage Segmentaion" / sub
        for jp in sorted((d / "Labels").rglob("*.json")):
            j = json.loads(jp.read_text())
            ip = d / "Images" / j["image"]["file_name"]
            shapes = [(a["category_id"], s) for a in j["annotations"] for s in a["segmentation"]]
            out.append(("damsegment", sub, ip, shapes))
    for jp in sorted((DS / "rc1841_extract/labels").rglob("*.json")):
        j = json.loads(jp.read_text())
        cands = list((DS / "rc1841_extract/images").rglob(jp.stem + ".*"))
        out.append(("rc1841", "all", cands[0] if cands else None, [(s["label"], s["points"]) for s in j.get("shapes", [])]))
    for split in ("train", "val", "test"):
        for jp in sorted((DS / f"mdmcs_extract/HRCDS/{split}_annotations").glob("*.json")):
            j = json.loads(jp.read_text())
            out.append(("mdmcs", split, DS / f"mdmcs_extract/HRCDS/{split}_image/{jp.stem}.jpg",
                        [(s["label"], s["points"]) for s in j.get("shapes", [])]))
    return out


def width(m):
    if not m.any():
        return 0.0
    cnts, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return float(2 * (m > 0).sum() / max(sum(cv2.arcLength(c, True) for c in cnts), 1))


def dhash(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def existing():
    md = ROOT / "models_data"
    folders = [md / f"{a}/{s}/images" for a in ("yolo_concrete", "ozgenel_tiles") for s in ("train", "val", "test")]
    folders += [DS / "ozgenel_extract/rgb", DS / "deepcrack_extract/train_img", DS / "deepcrack_extract/test_img",
                DS / "sutcrack_extract/1-Segmentation/Original Image"]
    hs = []
    for f in folders:
        for p in sorted(f.glob("*")) if f.exists() else []:
            im = cv2.imread(str(p))
            if im is not None:
                hs.append((str(p.relative_to(ROOT)), dhash(im)))
    return hs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old = existing()
    old_arr = np.stack([h for _, h in old])
    print("existing pictures hashed:", len(old), flush=True)
    rep, rows, new_h = {}, [], []
    for ds, sub, ip, shapes in items():
        r = rep.setdefault(ds, {"images": 0, "missing_image": 0, "sizes": collections.Counter(), "labels": collections.Counter(),
                                "images_with_label": collections.Counter(), "subsets": collections.Counter()})
        if ip is None or not ip.exists():
            r["missing_image"] += 1
            continue
        im = cv2.imread(str(ip))
        if im is None:
            r["missing_image"] += 1
            continue
        r["images"] += 1
        r["subsets"][sub] += 1
        r["sizes"][f"{im.shape[1]}x{im.shape[0]}"] += 1
        for lab in {str(l) for l, _ in shapes}:
            r["images_with_label"][lab] += 1
        for l, _ in shapes:
            r["labels"][str(l)] += 1
        cm = poly_mask(im.shape[:2], [p for l, p in shapes if l in CRACK[ds]])
        sm = poly_mask(im.shape[:2], [p for l, p in shapes if l in SPALL[ds]])
        w = width(cm)
        h = dhash(im)
        d = np.unpackbits(np.bitwise_xor(old_arr, h), axis=1).sum(1)
        k = int(d.argmin())
        rows.append({"ds": ds, "sub": sub, "image": str(ip.relative_to(DS)), "w": im.shape[1], "h": im.shape[0],
                     "crack_px": int((cm > 0).sum()), "spall_px": int((sm > 0).sum()), "mean_width_px": round(w, 2),
                     "width_ratio": round(w / min(im.shape[:2]), 4), "nearest_existing": old[k][0], "nearest_bits": int(d[k])})
        new_h.append((ds, str(ip.relative_to(DS)), h))
    # duplicates among the new pictures (within + between datasets)
    H = np.stack([h for _, _, h in new_h])
    dup_within, dup_between = collections.Counter(), []
    for i in range(len(new_h)):
        d = np.unpackbits(np.bitwise_xor(H[i + 1:], H[i]), axis=1).sum(1)
        for j in np.nonzero(d <= 10)[0]:
            a, b = new_h[i], new_h[i + 1 + j]
            if a[0] == b[0]:
                dup_within[a[0]] += 1
            else:
                dup_between.append((a[1], b[1], int(d[j])))
    summary = {}
    for ds, r in rep.items():
        rr = [x for x in rows if x["ds"] == ds]
        pos = [x for x in rr if x["crack_px"] > 0]
        wr = np.array([x["width_ratio"] for x in pos]) if pos else np.zeros(1)
        wp = np.array([x["mean_width_px"] for x in pos]) if pos else np.zeros(1)
        summary[ds] = {"images": r["images"], "missing_or_unreadable": r["missing_image"], "subsets": dict(r["subsets"]),
                       "sizes_top": dict(r["sizes"].most_common(5)), "n_sizes": len(r["sizes"]),
                       "polygons_per_class": dict(r["labels"]), "images_per_class": dict(r["images_with_label"]),
                       "images_with_crack": len(pos), "images_with_spalling": sum(1 for x in rr if x["spall_px"] > 0),
                       "crack_width_px_p10_p50_p90_max": [round(float(v), 1) for v in np.percentile(wp, [10, 50, 90, 100])],
                       "crack_width_ratio_p50_p90": [round(float(v), 4) for v in np.percentile(wr, [50, 90])],
                       "wide_crack_images": sum(1 for x in pos if x["width_ratio"] >= WIDE),
                       "near_dup_vs_existing_le20bits": sum(1 for x in rr if x["nearest_bits"] <= 20),
                       "closest_existing_bits_min": min(x["nearest_bits"] for x in rr) if rr else None,
                       "near_dup_pairs_within_le10bits": dup_within[ds]}
    res = {"summary": summary, "near_dup_pairs_between_new_sets_le10bits": dup_between[:30],
           "n_between": len(dup_between), "rows": rows}
    (ROOT / "models_data/mendeley_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"summary": summary, "n_between": len(dup_between), "between_examples": dup_between[:5]}, indent=1))
    # example sheet: 2 per dataset (the widest crack image + one with crack AND spalling if possible)
    rng = random.Random(0)
    pick = []
    for ds in ("damsegment", "rc1841", "mdmcs"):
        rr = [x for x in rows if x["ds"] == ds and x["crack_px"] > 0]
        rr.sort(key=lambda x: -x["width_ratio"])
        both = [x for x in rr if x["spall_px"] > 0]
        pick += [rr[0], (both[0] if both and both[0] is not rr[0] else rr[len(rr) // 3])]
    lookup = {(d, s, str(i.relative_to(DS))): sh for d, s, i, sh in items() if i is not None and i.exists()}
    cells = []
    for x in pick:
        im = cv2.imread(str(DS / x["image"]))
        sh = lookup[(x["ds"], x["sub"], x["image"])]
        cm = poly_mask(im.shape[:2], [p for l, p in sh if l in CRACK[x["ds"]]]) > 0
        sm = poly_mask(im.shape[:2], [p for l, p in sh if l in SPALL[x["ds"]]]) > 0
        om = poly_mask(im.shape[:2], [p for l, p in sh if l not in CRACK[x["ds"]] and l not in SPALL[x["ds"]]]) > 0
        ov = im.copy()
        ov[om] = (0, 200, 255)
        ov[sm] = (255, 80, 0)
        ov[cm] = (0, 0, 255)
        pair = np.hstack([im, cv2.addWeighted(im, 0.45, ov, 0.55, 0)])
        s = 600 / pair.shape[1]
        pair = cv2.resize(pair, (600, int(pair.shape[0] * s)))
        c = np.full((360, 600, 3), 255, np.uint8)
        c[:min(330, pair.shape[0]), :] = pair[:330]
        cv2.putText(c, f"{x['ds']}: {Path(x['image']).name[:30]}  width {x['mean_width_px']} px", (5, 352),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cells.append(c)
    head = np.full((40, 1200, 3), 255, np.uint8)
    cv2.putText(head, "red = crack (used), blue = spalling (not used), orange = other damage (not used)", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    cv2.imwrite(str(OUT / "mendeley_examples.png"), np.vstack([head] + [np.hstack(cells[i:i + 2]) for i in range(0, 6, 2)]))


if __name__ == "__main__":
    main()
