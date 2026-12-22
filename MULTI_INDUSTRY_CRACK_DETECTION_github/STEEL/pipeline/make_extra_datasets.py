r"""Convert the EXTRA crack datasets to 512x512 tiles + YOLO polygons, and build one combined training set.

Sources (downloaded once to models_data\datasets\, only READ here, never changed):
  zenodo  - BAM "Semantic Segmentation for Hot Cracking" (CC BY 4.0), weld surfaces under a light microscope.
            zip: dataset_upload/<wire 1-5>/<50|100>/{train,mask}/<n>.png   (images ~5000x3800, masks 255=crack)
            split by WIRE (no leakage): test = wire 3, val = wire 4, train = wires 1, 2, 5
  csb     - TU Eindhoven "Cracks in Steel Bridges" (CC BY-NC-ND 4.0, non-commercial use only) - see csb_* below
  roboflow- small CC BY 4.0 sets in YOLO format (added later)

Output (models_data\):
  extra_tiles\<source>\<split>\{images,masks}\*.png     512x512 tiles (masks 0/255) - masks kept for pixel tests
  yolo_combined\{train,val}\{images,labels}           our DATASET Train/Validation + all extra train/val tiles
  yolo_combined\data.yaml
Our original DATASET folder is only read.

Run:  .\.venv\Scripts\python.exe pipeline\make_extra_datasets.py zenodo        (one source)
      .\.venv\Scripts\python.exe pipeline\make_extra_datasets.py combine       (build yolo_combined)
"""
import json
import os
import random
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from part1_yolo_eval import ROOT, mask_to_polygons  # noqa: E402

BASE = Path(__file__).resolve().parents[1] / "models_data"
DL = BASE / "datasets"
TILES = BASE / "extra_tiles"
COMBINED = BASE / "yolo_combined"
OURS = BASE / "yolo_trainval"          # YOLO copy of our DATASET Train/Validation (make_yolo_trainset.py)
TILE = 512
MIN_CRACK_PX = 40                      # a tile counts as "crack" if it has at least this many crack pixels
NEG_PER_POS = 0.5                      # crack-free tiles kept per crack tile (teaches: scratches/ripples are not cracks)


def tiles_from(img, mask, scales, rng, max_neg_ratio=NEG_PER_POS, min_side=TILE):
    """Cut image+mask into 512 tiles at several scales. Returns list of (scale, y, x, img_tile, mask_tile)."""
    pos, neg = [], []
    for s in scales:
        if s != 1.0:
            im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            mk = (cv2.resize((mask > 127).astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > 0.3)
        else:
            im, mk = img, mask > 127
        h, w = mk.shape
        if min(h, w) < min_side:
            continue
        ys = list(range(0, h - TILE + 1, TILE)) + ([h - TILE] if (h - TILE) % TILE else [])
        xs = list(range(0, w - TILE + 1, TILE)) + ([w - TILE] if (w - TILE) % TILE else [])
        for y in ys:
            for x in xs:
                m = mk[y:y + TILE, x:x + TILE]
                item = (s, y, x, im[y:y + TILE, x:x + TILE], (m * 255).astype(np.uint8))
                (pos if m.sum() >= MIN_CRACK_PX else neg).append(item)
    rng.shuffle(neg)
    return pos + neg[:int(round(len(pos) * max_neg_ratio)) if pos else 1]


def save_tiles(items, out, stem):
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    n_pos = 0
    for s, y, x, it, mt in items:
        name = f"{stem}_s{int(s * 100)}_{y}_{x}.png"
        cv2.imwrite(str(out / "images" / name), it)
        cv2.imwrite(str(out / "masks" / name), mt)
        n_pos += int((mt > 0).sum() >= MIN_CRACK_PX)
    return len(items), n_pos


# ----------------------------------------------------------------------------- zenodo (weld microscopy)
ZEN_SPLIT = {"1": "train", "2": "train", "5": "train", "4": "val", "3": "test"}


def zenodo():
    zpath = DL / "zenodo_hotcrack_download" / "segmented.zip"
    out = TILES / "zenodo"
    rng = random.Random(0)
    stats = {}
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if "/train/" in n and n.endswith(".png")]
        for k, n in enumerate(sorted(names), 1):
            parts = n.split("/")                       # dataset_upload/<wire>/<mag>/train/<i>.png
            wire, mag, idx = parts[1], parts[2], Path(parts[-1]).stem
            mname = n.replace("/train/", "/mask/")
            if mname not in z.NameToInfo:
                continue
            split = ZEN_SPLIT.get(wire, "train")
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            mask = cv2.imdecode(np.frombuffer(z.read(mname), np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None or img.shape[:2] != mask.shape:
                continue
            # scales: 0.5 (fine detail) and 0.2 (whole-crack view, like small web photos of micrographs)
            items = tiles_from(img, mask, [0.5, 0.2], rng)
            a, p = save_tiles(items, out / split, f"zen_w{wire}_m{mag}_{idx}")
            st = stats.setdefault(split, [0, 0, 0])
            st[0] += 1; st[1] += a; st[2] += p
            if k % 50 == 0:
                print(f"  zenodo {k}/{len(names)} images", flush=True)
    print("zenodo [source images, tiles, tiles with crack]:", stats)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))


# ----------------------------------------------------------------------------- csb (steel bridges)
# Uses the authors' ready-made 512x512 "50_50" patch set (half crack / half no-crack, corrected masks).
# Patch names are "<n>_<source photo>.jpg" + "<n>_<source photo>mask.jpg". Train patches are split into
# train / val BY SOURCE PHOTO (10 % of photos -> val). The authors' own test patches = our csb test set.
# Checked 12 Dec 2026: no identical or near-identical pictures between CSB patches and our DATASET.
CSB_DIR = DL / "csb_extract" / "patch datasets" / "512_512" / "50_50"


def _csb_pairs(folder):
    for f in sorted(folder.glob("*.jpg")):
        if f.stem.endswith("mask"):
            continue
        m = f.with_name(f.stem + "mask.jpg")
        if m.exists():
            yield f, m


def csb():
    out = TILES / "csb"
    rng = random.Random(0)
    pairs = list(_csb_pairs(CSB_DIR / "train_corrected_50_50"))
    sources = sorted({f.stem.split("_", 1)[1] for f, _ in pairs})
    rng.shuffle(sources)
    val_src = set(sources[:max(1, len(sources) // 10)])
    jobs = [(f, m, "val" if f.stem.split("_", 1)[1] in val_src else "train") for f, m in pairs]
    jobs += [(f, m, "test") for f, m in _csb_pairs(CSB_DIR / "test_corrected_50_50")]
    stats = {}
    for f, m, split in jobs:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = ((mask > 127) * 255).astype(np.uint8)      # masks are JPEG (lossy) -> clean 0/255
        d = out / split
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "masks").mkdir(parents=True, exist_ok=True)
        name = "csb_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in f.stem) + ".png"
        cv2.imwrite(str(d / "images" / name), img)
        cv2.imwrite(str(d / "masks" / name), mask)
        st = stats.setdefault(split, [0, 0])
        st[0] += 1
        st[1] += int((mask > 0).sum() >= MIN_CRACK_PX)
    stats["source_photos"] = {"train": len(sources) - len(val_src), "val": len(val_src)}
    print("csb [patches, with crack]:", stats)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))


# ----------------------------------------------------------------------------- combine
def _link_or_copy(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)                     # same drive: hard link, no extra space
    except OSError:
        shutil.copy2(src, dst)


def combine():
    for split in ("train", "val"):
        (COMBINED / split / "images").mkdir(parents=True, exist_ok=True)
        (COMBINED / split / "labels").mkdir(parents=True, exist_ok=True)
        # 1) our own dataset (already in YOLO format)
        for img in (OURS / split / "images").glob("*.png"):
            _link_or_copy(img, COMBINED / split / "images" / f"ours_{img.name}")
            _link_or_copy(OURS / split / "labels" / f"{img.stem}.txt", COMBINED / split / "labels" / f"ours_{img.stem}.txt")
        # 2) every extra source that has tiles for this split
        for src in sorted(p for p in TILES.iterdir() if p.is_dir()):
            d = src / split
            if not d.exists():
                continue
            for img in (d / "images").glob("*.png"):
                _link_or_copy(img, COMBINED / split / "images" / img.name)
                polys = mask_to_polygons(cv2.imread(str(d / "masks" / img.name), cv2.IMREAD_GRAYSCALE))
                (COMBINED / split / "labels" / f"{img.stem}.txt").write_text(
                    "\n".join("0 " + " ".join(f"{v:.6f}" for v in p.flatten()) for p in polys))
        n = len(list((COMBINED / split / "images").glob("*.png")))
        print(f"combined {split}: {n} images")
    (COMBINED / "data.yaml").write_text(f"# no 'path:' -> Ultralytics uses this file's folder (portable)\ntrain: train/images\nval: val/images\nnames:\n  0: crack\n")
    print("Wrote", COMBINED / "data.yaml")


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"zenodo": zenodo, "csb": csb, "combine": combine}[job]()
