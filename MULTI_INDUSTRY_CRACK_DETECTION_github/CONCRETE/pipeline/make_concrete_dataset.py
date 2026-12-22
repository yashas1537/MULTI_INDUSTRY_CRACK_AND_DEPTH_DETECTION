r"""Build the CONCRETE crack training/test data (YOLO segmentation format) from FREE public datasets.

Sources (downloaded once into models_data\datasets\, only READ here, never changed):
  crackseg9k_download\Final-Dataset-Vol1.zip + Vol2.zip   CrackSeg9k, Harvard Dataverse doi:10.7910/DVN/EGIEBY,
                                                           licence CC0 1.0 (checked on the Dataverse API, 13 Dec 2026)
      USED (concrete walls only):  Rissbilder (2,736 crack tiles), Volker (427 crack tiles),
                                   noncrack (1,411 concrete walls WITHOUT cracks -> teaches "no crack")
      NOT USED: CRACK500, GAPS, CFD, CrackTree (roads/asphalt), DeepCrack (mixed with asphalt roads),
                Ceramic (tiles), masonry (a_/b_/c_/d_/h_ files)
  ozgenel_download\ (optional, CC BY 4.0, Mendeley doi:10.17632/jwsn7tfbrp.1) - added by `ozgenel` if present.

Split: by SOURCE PHOTO (e.g. Rissbilder ..._9S6A2812_..., Volker_DSC01681_..., concrete_wall_38_...), seeded,
70 % train / 15 % val / 15 % test, per source. CrackSeg9k's own train.txt/test.txt is NOT used, because it puts
tiles of the same photo into both train and test. Near-duplicate check (dHash, <= 3 bits) across splits: any
val/test image too similar to a train image is dropped. TEST IS NEVER USED FOR TRAINING OR TUNING.

Output: models_data\yolo_concrete\{train,val,test}\{images,masks,labels}  + data.yaml (train/val) + split_report.json
Run:  .\.venv\Scripts\python.exe pipeline\make_concrete_dataset.py crackseg9k
"""
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "models_data"
DL = MD / "datasets"
OUT = MD / "yolo_concrete"
USE_PREFIX = ("Rissbilder", "Volker", "noncrack")
SPLIT = (0.70, 0.15, 0.15)
SEED = 0
MIN_AREA = 10            # same as the steel labels (part1_yolo_eval.mask_to_polygons)


def mask_to_polygons(mask):
    """Same conversion as the steel project: one polygon per separate white region (>= 10 px)."""
    h, w = mask.shape
    contours, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA or len(c) < 3:
            continue
        pts = c.reshape(-1, 2).astype(np.float32)
        pts[:, 0] /= w
        pts[:, 1] /= h
        polys.append(pts.clip(0, 1))
    return polys


def dhash(img, size=8):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def source_photo(name):
    if name.startswith("Rissbilder"):
        m = re.match(r"Rissbilder_for_Florian_([^_]+)_", name)
    elif name.startswith("Volker"):
        m = re.match(r"Volker_([^_]+)_", name)
    else:
        m = re.match(r"noncrack_noncrack_(concrete_wall_\d+)_", name)
    return (name.split("_")[0], m.group(1) if m else name)


def crackseg9k():
    d = DL / "crackseg9k_download"
    z1 = zipfile.ZipFile(d / "Final-Dataset-Vol1.zip")
    z2 = zipfile.ZipFile(d / "Final-Dataset-Vol2.zip")
    imgs = {}
    for z in (z1, z2):
        for n in z.namelist():
            if "/Images" in n and n.lower().endswith(".png"):
                imgs[n.split("/")[-1]] = (z, n)
    masks = {n.split("/")[-1]: n for n in z1.namelist() if "/Final_Masks/Masks/" in n and n.endswith(".png")}
    names = sorted(n for n in imgs if n.startswith(USE_PREFIX))
    missing_mask = [n for n in names if n not in masks]
    names = [n for n in names if n in masks]

    # ---- split by source photo, per source dataset
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for n in names:
        groups[source_photo(n)].append(n)
    split_of = {}
    by_src = defaultdict(list)
    for g in groups:
        by_src[g[0]].append(g)
    for src, gl in sorted(by_src.items()):
        gl = sorted(gl)
        rng.shuffle(gl)
        a, b = int(len(gl) * SPLIT[0]), int(len(gl) * (SPLIT[0] + SPLIT[1]))
        for i, g in enumerate(gl):
            split_of[g] = "train" if i < a else ("val" if i < b else "test")

    # ---- read, hash, write
    rows, hashes = [], {}
    for sp in ("train", "val", "test"):
        for sub in ("images", "masks", "labels"):
            (OUT / sp / sub).mkdir(parents=True, exist_ok=True)
    for n in names:
        z, p = imgs[n]
        img = cv2.imdecode(np.frombuffer(z.read(p), np.uint8), cv2.IMREAD_COLOR)
        mk = cv2.imdecode(np.frombuffer(z1.read(masks[n]), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None or mk is None:
            continue
        if mk.shape != img.shape[:2]:
            mk = cv2.resize(mk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mk = ((mk > 127) * 255).astype(np.uint8)
        g = source_photo(n)
        rows.append({"name": n, "src": g[0], "photo": g[1], "split": split_of[g], "crack_px": int((mk > 0).sum())})
        hashes[n] = (dhash(img), img, mk)

    # ---- near-duplicate check across splits (val/test image too similar to any train image -> dropped)
    train_h = np.array([hashes[r["name"]][0] for r in rows if r["split"] == "train"], dtype=np.uint64)
    dropped = []
    for r in rows:
        if r["split"] == "train":
            continue
        h = np.uint64(hashes[r["name"]][0])
        x = np.bitwise_xor(train_h, h)
        dist = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([64])
        if dist.min() <= 3:
            dropped.append((r["name"], int(dist.min())))
            r["split"] = "dropped_near_duplicate"

    for r in rows:
        if r["split"] not in ("train", "val", "test"):
            continue
        _, img, mk = hashes[r["name"]]
        stem = "cs9k_" + Path(r["name"]).stem
        sp = OUT / r["split"]
        cv2.imwrite(str(sp / "images" / f"{stem}.png"), img)
        cv2.imwrite(str(sp / "masks" / f"{stem}.png"), mk)
        polys = mask_to_polygons(mk)
        (sp / "labels" / f"{stem}.txt").write_text(
            "\n".join("0 " + " ".join(f"{v:.6f}" for v in p.flatten()) for p in polys))

    (OUT / "data.yaml").write_text("# no 'path:' -> Ultralytics uses this file's folder (portable)\n"
                                   "train: train/images\nval: val/images\nnames:\n  0: crack\n")
    rep = {"source": "CrackSeg9k (CC0 1.0) - concrete walls only: " + ", ".join(USE_PREFIX),
           "split_rule": "by source photo, seeded 70/15/15 per source; CrackSeg9k train/test lists not used",
           "missing_mask": missing_mask, "near_duplicates_dropped": dropped,
           "counts": {sp: dict(Counter(r["src"] for r in rows if r["split"] == sp)) for sp in ("train", "val", "test")},
           "photos": {sp: len({(r["src"], r["photo"]) for r in rows if r["split"] == sp}) for sp in ("train", "val", "test")},
           "with_crack": {sp: sum(1 for r in rows if r["split"] == sp and r["crack_px"] >= 40) for sp in ("train", "val", "test")}}
    # photo overlap check (must be empty)
    ph = {sp: {(r["src"], r["photo"]) for r in rows if r["split"] == sp} for sp in ("train", "val", "test")}
    rep["photo_overlap_train_test"] = len(ph["train"] & ph["test"])
    rep["photo_overlap_train_val"] = len(ph["train"] & ph["val"])
    (OUT / "split_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "near_duplicates_dropped"}, indent=1))
    print("near-duplicates dropped:", len(dropped))


# ----------------------------------------------------------------------------- Özgenel (CC BY 4.0)
# concreteCrackSegmentationDataset.rar (Mendeley doi:10.17632/jwsn7tfbrp.1, 745,914,150 bytes, SHA-256 1B8458AB...6B2)
# extracted to datasets\ozgenel_extract\{rgb,BW}\<n>.jpg : 458 full photos (about 4032x3024) of concrete cracks.
# Neighbouring numbers often show the SAME crack (e.g. 124/125, 420/421) -> split by BLOCKS of 20 consecutive
# numbers, and drop any val/test photo within +-2 numbers of a photo in another split. Then dHash checks.
OZ_DIR = DL / "ozgenel_extract"
OZ_OUT = MD / "ozgenel_tiles"
OZ_BLOCK = 20
OZ_SCALES = (0.5, 0.25)        # 0.5 = detail, 0.25 = whole-crack view (like a phone photo made smaller)
TILE = 512
MIN_CRACK_PX = 40
NEG_PER_POS = 0.5


def _tiles(img, mask, rng):
    """Same 512-tile cutting as STEEL make_extra_datasets.tiles_from (crack tiles + 0.5 crack-free per crack tile)."""
    pos, neg = [], []
    for s in OZ_SCALES:
        im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        mk = cv2.resize((mask > 127).astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > 0.3
        h, w = mk.shape
        if min(h, w) < TILE:
            continue
        ys = list(range(0, h - TILE + 1, TILE)) + ([h - TILE] if (h - TILE) % TILE else [])
        xs = list(range(0, w - TILE + 1, TILE)) + ([w - TILE] if (w - TILE) % TILE else [])
        for y in ys:
            for x in xs:
                m = mk[y:y + TILE, x:x + TILE]
                item = (s, y, x, im[y:y + TILE, x:x + TILE], (m * 255).astype(np.uint8))
                (pos if m.sum() >= MIN_CRACK_PX else neg).append(item)
    rng.shuffle(neg)
    return pos + neg[:int(round(len(pos) * NEG_PER_POS)) if pos else 1]


def _hamming_min(h, arr):
    if not len(arr):
        return 64
    x = np.bitwise_xor(arr, np.uint64(h))
    return int(min(bin(int(v)).count("1") for v in x))


def ozgenel():
    photos = {}
    for p in sorted((OZ_DIR / "rgb").iterdir()):
        m = OZ_DIR / "BW" / p.name
        if p.suffix.lower() == ".jpg" and m.exists() and p.stem.isdigit():
            photos[int(p.stem)] = (p, m)
    nums = sorted(photos)
    blocks = sorted({n // OZ_BLOCK for n in nums})
    rng = random.Random(SEED)
    rng.shuffle(blocks)
    # assign whole blocks until each split has its share of PHOTOS
    per_block = Counter(n // OZ_BLOCK for n in nums)
    split_of_block, done = {}, 0
    for b in blocks:
        frac = done / len(nums)
        split_of_block[b] = "train" if frac < SPLIT[0] else ("val" if frac < SPLIT[0] + SPLIT[1] else "test")
        done += per_block[b]
    split = {n: split_of_block[n // OZ_BLOCK] for n in nums}
    # border rule: a val/test photo within +-2 numbers of a photo in ANOTHER split is dropped
    border = []
    for n in nums:
        if split[n] == "train":
            continue
        if any(split.get(k) not in (None, split[n]) for k in range(n - 2, n + 3) if k != n and k in split):
            border.append(n)
    for n in border:
        split[n] = "dropped_border"

    # CrackSeg9k hashes (all splits of yolo_concrete) for the cross-dataset duplicate check
    cs_h = np.array([dhash(cv2.imread(str(p))) for sp in ("train", "val", "test")
                     for p in (OUT / sp / "images").glob("*.png")], dtype=np.uint64)
    print("CrackSeg9k images hashed:", len(cs_h), flush=True)

    rng = random.Random(SEED)
    for sp in ("train", "val", "test"):
        for sub in ("images", "masks", "labels"):
            (OZ_OUT / sp / sub).mkdir(parents=True, exist_ok=True)
    tiles = []            # (split, photo, name, hash)
    cs_min = []
    for k, n in enumerate(nums, 1):
        sp = split[n]
        if sp not in ("train", "val", "test"):
            continue
        p, m = photos[n]
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        mk = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
        if img is None or mk is None:
            continue
        if mk.shape != img.shape[:2]:
            mk = cv2.resize(mk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        # whole photo vs CrackSeg9k (would catch the same picture used in both datasets)
        cs_min.append((n, _hamming_min(dhash(img), cs_h)))
        for s, y, x, it, mt in _tiles(img, mk, rng):
            name = f"oz_{n:03d}_s{int(s * 100)}_{y}_{x}"
            tiles.append({"split": sp, "photo": n, "name": name, "hash": dhash(it), "crack": int((mt > 0).sum() >= MIN_CRACK_PX),
                          "cs_min": _hamming_min(dhash(it), cs_h)})
            cv2.imwrite(str(OZ_OUT / sp / "images" / f"{name}.png"), it)
            cv2.imwrite(str(OZ_OUT / sp / "masks" / f"{name}.png"), mt)
            polys = mask_to_polygons(mt)
            (OZ_OUT / sp / "labels" / f"{name}.txt").write_text(
                "\n".join("0 " + " ".join(f"{v:.6f}" for v in q.flatten()) for q in polys))
        if k % 50 == 0:
            print(f"  ozgenel {k}/{len(nums)} photos, {len(tiles)} tiles", flush=True)

    # near-duplicate tiles across splits (val/test tile too similar to a train tile -> removed)
    tr = np.array([t["hash"] for t in tiles if t["split"] == "train"], dtype=np.uint64)
    dropped = []
    for t in tiles:
        if t["split"] != "train" and _hamming_min(t["hash"], tr) <= 3:
            for sub, ext in (("images", "png"), ("masks", "png"), ("labels", "txt")):
                (OZ_OUT / t["split"] / sub / f"{t['name']}.{ext}").unlink(missing_ok=True)
            dropped.append(t["name"])
            t["split"] = "dropped_near_duplicate"
    rep = {"source": "Özgenel concrete crack segmentation (CC BY 4.0, Mendeley doi:10.17632/jwsn7tfbrp.1)",
           "split_rule": f"blocks of {OZ_BLOCK} consecutive photo numbers, seeded 70/15/15 by photos; val/test photos "
                         "within +-2 numbers of another split dropped; tiles 512 at scales " + str(OZ_SCALES),
           "photos": {sp: len({t['photo'] for t in tiles if t['split'] == sp}) for sp in ("train", "val", "test")},
           "photos_dropped_border": border,
           "tiles": {sp: sum(1 for t in tiles if t["split"] == sp) for sp in ("train", "val", "test")},
           "tiles_with_crack": {sp: sum(t["crack"] for t in tiles if t["split"] == sp) for sp in ("train", "val", "test")},
           "tiles_dropped_near_duplicate": len(dropped),
           "vs_crackseg9k": {"photo_min_bits": sorted(d for _, d in cs_min)[:10],
                             "tile_min_bits_lowest10": sorted(t["cs_min"] for t in tiles)[:10],
                             "tiles_within_3_bits": [t["name"] for t in tiles if t["cs_min"] <= 3]}}
    ph = {sp: {t["photo"] for t in tiles if t["split"] == sp} for sp in ("train", "val", "test")}
    rep["photo_overlap_train_test"] = len(ph["train"] & ph["test"])
    rep["photo_overlap_train_val"] = len(ph["train"] & ph["val"])
    (OZ_OUT / "split_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


# ----------------------------------------------------------------------------- combined set
COMB = MD / "yolo_concrete_combined"


def combine():
    """CrackSeg9k (yolo_concrete, unchanged) + Özgenel tiles -> yolo_concrete_combined (hard links, train/val only)."""
    import os
    import shutil
    n = Counter()
    for sp in ("train", "val"):
        for sub in ("images", "labels"):
            (COMB / sp / sub).mkdir(parents=True, exist_ok=True)
        for src in (OUT, OZ_OUT):
            for img in (src / sp / "images").glob("*.png"):
                for a, b in ((img, COMB / sp / "images" / img.name),
                             (src / sp / "labels" / f"{img.stem}.txt", COMB / sp / "labels" / f"{img.stem}.txt")):
                    if not b.exists():
                        try:
                            os.link(a, b)
                        except OSError:
                            shutil.copy2(a, b)
                n[(sp, src.name)] += 1
    (COMB / "data.yaml").write_text("# no 'path:' -> Ultralytics uses this file's folder (portable)\n"
                                    "train: train/images\nval: val/images\nnames:\n  0: crack\n")
    print({f"{a}/{b}": v for (a, b), v in n.items()})


if __name__ == "__main__":
    {"crackseg9k": crackseg9k, "ozgenel": ozgenel, "combine": combine}[sys.argv[1]]()
