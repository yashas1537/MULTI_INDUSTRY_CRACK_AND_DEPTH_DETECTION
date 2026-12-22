r"""STEEL data for the big-crack round (STEEL data only - never concrete).

Sources
  CSB "entire images" (full-size steel bridge photos 4608x3456 etc., crack pixels in JSON as [row, col]),
     4TU doi 10.4121/6162a9b6-2a20-4600-8207-e9dcd53a264a, CC BY-NC-ND 4.0 (study/research use only).
     models_data\datasets\csb_entire_extract\entire images\{crack,nocrack}_{train,test}\
  Our DATASET (public Steelcrack/BGCrack set) - only re-used as ZOOMED-OUT mosaics, never added twice as-is.

Split (by source photo, no leakage)
  test  = the authors' *_test photos (same photos as our existing csb tile test set)
  val   = train photos whose source photo is in our existing csb tile VAL set (same photos as before)
  train = all other train photos
  + near-duplicate check (256-bit dHash of the whole photo): train photos too similar to a val/test photo dropped.

Outputs
  models_data\csb_full\{val,test}\{images,masks}     full photos (max side 2048) for the big-photo TESTS
  models_data\bigcrack_tiles\{train,val}\{images,masks,labels}
        zoomed-out 512 pieces: each CSB photo shrunk so its short side is 512 px (whole photo in view) and
        1024 px (half view); crack pieces + 0.5 crack-free pieces per crack piece; crack-free photos: 2 pieces each
        DATASET Train/Validation as 2x2 (1/2 size) and 3x3 (1/3 size) mosaics -> cracks seen smaller / zoomed out
  models_data\yolo_bigcrack.yaml   = experiment6 data (combined + our Train twice) + bigcrack_tiles

Run:  .\.venv\Scripts\python.exe -I pipeline\make_bigcrack_steel.py check|build
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from part1_yolo_eval import mask_to_polygons  # noqa: E402

MD = ROOT / "models_data"
ENT = MD / "datasets/csb_entire_extract/entire images"
FULL = MD / "csb_full"
TILES = MD / "bigcrack_tiles"
TILE = 512
MIN_POS = 20
DUP_BITS = 20          # 256-bit dHash distance at or below this = near-duplicate photo


def sanitize(s):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)


def photos():
    out = []
    for sub in sorted(ENT.iterdir()):
        for img in sorted(sub.iterdir()):
            if img.suffix.lower() in (".jpg", ".jpeg") and img.with_suffix(".json").exists():
                out.append((sub.name, img))
    return out


def load(img_p):
    im = cv2.imread(str(img_p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    pts = np.array(json.loads(img_p.with_suffix(".json").read_text())["crack pixels"], int).reshape(-1, 2)
    m = np.zeros(im.shape[:2], np.uint8)
    ok = (pts[:, 0] < m.shape[0]) & (pts[:, 1] < m.shape[1])
    m[pts[ok, 0], pts[ok, 1]] = 255
    return im, m, float(ok.mean()) if len(ok) else 1.0


def dhash256(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def ham(a, b):
    return int(np.unpackbits(a ^ b).sum())


def val_sources():
    names = [p.stem for p in (MD / "extra_tiles/csb/val/images").glob("*.png")]
    return {n.split("_", 2)[2] if n.count("_") >= 2 else n for n in names}      # csb_<n>_<source>


def split_of(sub, img_p, vsrc):
    if sub.endswith("_test"):
        return "test"
    return "val" if sanitize(img_p.stem) in vsrc else "train"


def shrink(im, m, s):
    im2 = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m2 = (cv2.resize((m > 0).astype(np.float32), (im2.shape[1], im2.shape[0]), interpolation=cv2.INTER_AREA) > 0.25)
    return im2, (m2 * 255).astype(np.uint8)


def cut(im, m):
    h, w = m.shape
    ys = sorted({0, max(0, h - TILE)} | set(range(0, max(1, h - TILE), TILE)))
    xs = sorted({0, max(0, w - TILE)} | set(range(0, max(1, w - TILE), TILE)))
    for y in ys:
        for x in xs:
            yield y, x, im[y:y + TILE, x:x + TILE], m[y:y + TILE, x:x + TILE]


def save(split, name, im, m):
    d = TILES / split
    for sub in ("images", "masks", "labels"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / "images" / f"{name}.png"), im)
    cv2.imwrite(str(d / "masks" / f"{name}.png"), m)
    polys = mask_to_polygons(m)
    (d / "labels" / f"{name}.txt").write_text("\n".join("0 " + " ".join(f"{v:.6f}" for v in p.flatten()) for p in polys))


def check():
    vsrc = val_sources()
    ph = photos()
    info, hashes = [], {}
    for sub, p in ph:
        im, m, inrange = load(p)
        sp = split_of(sub, p, vsrc)
        hashes[(sub, p.name)] = (sp, dhash256(im))
        if m.any():
            cnts, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            per = sum(cv2.arcLength(c, True) for c in cnts)
            width = 2 * (m > 0).sum() / max(per, 1)
        else:
            width = 0
        info.append({"sub": sub, "photo": p.name, "split": sp, "size": list(im.shape[:2]), "crack_px": int((m > 0).sum()),
                     "mean_width_px": round(float(width), 1), "json_in_range": inrange})
    # near duplicates between splits
    keys = list(hashes)
    dups, closest = [], []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if hashes[a][0] == hashes[b][0]:
                continue
            d = ham(hashes[a][1], hashes[b][1])
            closest.append((d, a, b))
            if d <= DUP_BITS:
                dups.append((d, a, b))
    closest.sort()
    by = {}
    for r in info:
        by.setdefault(r["split"], []).append(r)
    rep = {"photos_per_split": {k: len(v) for k, v in by.items()},
           "crack_photos_per_split": {k: sum(1 for r in v if r["crack_px"]) for k, v in by.items()},
           "val_sources_matched": sum(1 for r in info if r["split"] == "val"),
           "mean_crack_width_px_percentiles(p10,p50,p90,max)": list(np.percentile([r["mean_width_px"] for r in info if r["crack_px"]],
                                                                               [10, 50, 90, 100]).round(1)),
           "width_as_pct_of_short_side_p50_p90": list(np.percentile([100 * r["mean_width_px"] / min(r["size"]) for r in info if r["crack_px"]],
                                                                   [50, 90]).round(2)),
           "json_out_of_range_photos": [r["photo"] for r in info if r["json_in_range"] < 1],
           "near_duplicates_between_splits(<=%d bits)" % DUP_BITS: [(d, a, b) for d, a, b in dups],
           "closest_pairs_between_splits": [(d, a, b) for d, a, b in closest[:8]]}
    MD.joinpath("bigcrack_check.json").write_text(json.dumps({"report": rep, "photos": info}, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


def build():
    chk = json.loads(MD.joinpath("bigcrack_check.json").read_text())
    drop = set()
    for d, a, b in chk["report"]["near_duplicates_between_splits(<=%d bits)" % DUP_BITS]:
        for k in (a, b):                                       # drop the TRAIN member of a near-duplicate pair
            if next(r for r in chk["photos"] if r["sub"] == k[0] and r["photo"] == k[1])["split"] == "train":
                drop.add(tuple(k))
    vsrc = val_sources()
    # neighbour rule: consecutive camera numbers often show the SAME spot (checked: test 5200 = train 5199).
    # A train photo with the same name prefix and a number within +-3 of a val/test photo is left out.
    import re

    def key(name):
        mt = re.match(r"^(\D*)(\d+)", Path(name).stem)
        return (mt.group(1).upper(), int(mt.group(2))) if mt else None
    held = [key(p.name) for sub, p in photos() if split_of(sub, p, vsrc) != "train"]
    held = [k for k in held if k]
    for sub, p in photos():
        k = key(p.name)
        if split_of(sub, p, vsrc) == "train" and k and any(k[0] == h[0] and abs(k[1] - h[1]) <= 3 for h in held):
            drop.add((sub, p.name))
    rng = random.Random(0)
    stats = {}
    for sub, p in photos():
        if (sub, p.name) in drop:
            continue
        sp = split_of(sub, p, vsrc)
        im, m, _ = load(p)
        stem = "bc_csb_" + sanitize(p.stem)
        if sp in ("val", "test"):                              # full photos for the big-photo tests
            s = min(1.0, 2048 / max(im.shape[:2]))
            fi, fm = shrink(im, m, s) if s < 1 else (im, m)
            for sub2 in ("images", "masks"):
                (FULL / sp / sub2).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(FULL / sp / "images" / f"{stem}.png"), fi)
            cv2.imwrite(str(FULL / sp / "masks" / f"{stem}.png"), fm)
        if sp == "test":
            continue
        st = stats.setdefault(sp, {"pos": 0, "neg": 0})
        short = min(im.shape[:2])
        pos, neg = [], []
        for target in (512, 1024):                             # zoomed-out views (whole photo / half photo)
            si, sm = shrink(im, m, target / short)
            for y, x, ti, tm in cut(si, sm):
                (pos if (tm > 0).sum() >= MIN_POS else neg).append((f"{stem}_z{target}_{y}_{x}", ti, tm))
        rng.shuffle(neg)
        keep = pos + neg[:max(2 if not pos else 0, int(round(0.5 * len(pos))))]
        for name, ti, tm in keep:
            save(sp, name, ti, tm)
            st["pos" if (tm > 0).sum() >= MIN_POS else "neg"] += 1
    # zoomed-out mosaics of our own DATASET (2x2 at 1/2 size, 3x3 at 1/3 size)
    for split, folder in (("train", ROOT / "DATASET/Train"), ("val", ROOT / "DATASET/Validation")):
        imgs = sorted((folder / "images").glob("*.png"))
        st = stats.setdefault(split, {"pos": 0, "neg": 0})
        st.setdefault("mosaic", 0)
        for k in (2, 3):
            order = imgs[:]
            rng.shuffle(order)
            cell = TILE // k
            for gi in range(len(order) // (k * k)):
                group = order[gi * k * k:(gi + 1) * k * k]
                mi = np.zeros((cell * k, cell * k, 3), np.uint8)
                mm = np.zeros((cell * k, cell * k), np.uint8)
                for j, ip in enumerate(group):
                    r, c = divmod(j, k)
                    a = cv2.resize(cv2.imread(str(ip)), (cell, cell), interpolation=cv2.INTER_AREA)
                    b = cv2.imread(str(folder / "masks" / ip.name), cv2.IMREAD_GRAYSCALE)
                    b = (cv2.resize((b > 127).astype(np.float32), (cell, cell), interpolation=cv2.INTER_AREA) > 0.25) * 255
                    mi[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = a
                    mm[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = b
                mi = cv2.resize(mi, (TILE, TILE), interpolation=cv2.INTER_LINEAR)
                mm = cv2.resize(mm, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
                save(split, f"bc_ours_mosaic{k}x{k}_{gi}", mi, mm)
                st["mosaic"] += 1
    (MD / "yolo_bigcrack.yaml").write_text(
        "# no 'path:' -> Ultralytics uses this file's folder (portable)\n"
        "# big-crack round: experiment6 data (combined + our Train twice) + zoomed-out CSB pieces + DATASET mosaics\n"
        "train:\n  - yolo_combined/train/images\n  - yolo_trainval/train/images\n  - bigcrack_tiles/train/images\n"
        "val:\n  - yolo_combined/val/images\n  - bigcrack_tiles/val/images\nnames:\n  0: crack\n", encoding="utf-8")
    stats["dropped_train_photos(near-duplicate or neighbour of val/test)"] = len(drop)
    stats["dropped_list"] = sorted(map(list, drop))
    stats["full_photos"] = {s: len(list((FULL / s / "images").glob("*.png"))) for s in ("val", "test")}
    (TILES / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    {"check": check, "build": build}[sys.argv[1]]()
