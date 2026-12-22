r"""CONCRETE data for the big/wide-crack round (concrete/pavement data only - never steel).

Sources (licences checked 14 Dec 2026)
  DeepCrack  (Liu et al. 2019, github.com/yhlleo/DeepCrack) - "RESTRICTED to non-commercial research and educational
             purposes" -> OK for this study. 537 photos 544x384, binary labels. Many WIDE cracks (219 photos >= 2 %).
  SUT-Crack  (Mendeley gsbmknrhkv v6, CC BY 4.0) - 130 asphalt photos 3024x4032 with segmentation labels.
  Our existing train data (CrackSeg9k walls + Ozgenel tiles) - only re-used as ZOOMED-OUT mosaics.
  NOT used: CRACK500 bundle (no licence stated), big_crack_examples (internet photos, TEST ONLY).

Split (by source photo, no leakage)
  DeepCrack: test = authors' test list; train groups (name before '-') that also appear in test are DROPPED;
             val = 15 % of the remaining train groups (seeded); train = rest.
  SUT-Crack: photos numbered 1..130 -> blocks of 5 consecutive numbers (same street) -> 70/15/15 by block (seeded).
  + near-duplicate check (256-bit dHash): any train photo within 20 bits of a val/test photo is dropped.

Outputs (models_data\)
  newcon_eval\{deepcrack,sut_full}\{val,test}\{images,masks}   pictures for the tests (SUT max side 2048)
  bigcrack_tiles\{train,val}\{images,masks,labels}             512 training pieces at several zoom levels:
      DeepCrack: whole photo (long side 512) + 2x2 mosaics (half size = zoomed out)
      SUT: photo shrunk to short side 512 (whole street view), 1024 and 2048 -> 512 pieces; crack pieces + 0.5
           crack-free pieces per crack piece
      existing train data: 2x2 and 3x3 mosaics (zoomed out), 800 of each
  yolo_bigcrack.yaml = concrete2 data (yolo_concrete_combined) + bigcrack_tiles

Run:  .\.venv\Scripts\python.exe -I pipeline\make_bigcrack_concrete.py
"""
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from make_concrete_dataset import mask_to_polygons  # noqa: E402

MD = ROOT / "models_data"
DS = MD / "datasets"
EVAL = MD / "newcon_eval"
TILES = MD / "bigcrack_tiles"
TILE = 512
MIN_POS = 20
DUP_BITS = 20
N_MOSAIC = 800


def dhash256(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def ham(a, b):
    return int(np.unpackbits(a ^ b).sum())


def shrink(im, m, s):
    im2 = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m2 = cv2.resize((m > 0).astype(np.float32), (im2.shape[1], im2.shape[0]), interpolation=cv2.INTER_AREA) > 0.25
    return im2, (m2 * 255).astype(np.uint8)


def cut(im, m):
    h, w = m.shape
    ys = sorted({0, max(0, h - TILE)} | set(range(0, max(1, h - TILE), TILE)))
    xs = sorted({0, max(0, w - TILE)} | set(range(0, max(1, w - TILE), TILE)))
    for y in ys:
        for x in xs:
            yield y, x, im[y:y + TILE, x:x + TILE], m[y:y + TILE, x:x + TILE]


def save(base, name, im, m, labels=True):
    for sub in ("images", "masks") + (("labels",) if labels else ()):
        (base / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(base / "images" / f"{name}.png"), im)
    cv2.imwrite(str(base / "masks" / f"{name}.png"), m)
    if labels:
        polys = mask_to_polygons(m)
        (base / "labels" / f"{name}.txt").write_text("\n".join("0 " + " ".join(f"{v:.6f}" for v in p.flatten()) for p in polys))


def read(ip, lp):
    im = cv2.imread(str(ip))
    m = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE)
    if m.shape != im.shape[:2]:
        m = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    return im, ((m > 127) * 255).astype(np.uint8)


def photos():
    """[(dataset, split, group, image path, label path)]"""
    rng = random.Random(0)
    out = []
    d = DS / "deepcrack_extract"
    grp = lambda p: p.stem.split("-")[0]                       # noqa: E731
    test_groups = {grp(p) for p in (d / "test_img").glob("*")}
    train_groups = sorted({grp(p) for p in (d / "train_img").glob("*")} - test_groups)
    rng.shuffle(train_groups)
    val_groups = set(train_groups[:round(0.15 * len(train_groups))])
    for split in ("train", "test"):
        for ip in sorted((d / f"{split}_img").glob("*")):
            g = grp(ip)
            sp = "test" if split == "test" else ("drop_shared_group" if g in test_groups else "val" if g in val_groups else "train")
            out.append(("deepcrack", sp, g, ip, d / f"{split}_lab/{ip.stem}.png"))
    s = DS / "sutcrack_extract/1-Segmentation"
    ims = sorted((s / "Original Image").glob("*"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    blocks = sorted({(int(re.sub(r"\D", "", p.stem)) - 1) // 5 for p in ims})
    rng.shuffle(blocks)
    nb = len(blocks)
    bsplit = {b: ("test" if i < round(0.15 * nb) else "val" if i < round(0.30 * nb) else "train") for i, b in enumerate(blocks)}
    for ip in ims:
        b = (int(re.sub(r"\D", "", ip.stem)) - 1) // 5
        lp = next(iter((s / "Ground Truth").glob(ip.stem + ".*")))
        out.append(("sut", bsplit[b], f"block{b}", ip, lp))
    return out


def main():
    ph = photos()
    rng = random.Random(1)
    # near-duplicate check between splits (within each dataset and across the two)
    hashes = [(ds, sp, ip, dhash256(cv2.imread(str(ip)))) for ds, sp, g, ip, lp in ph if sp != "drop_shared_group"]
    held = [h for h in hashes if h[1] in ("val", "test")]
    drop_dup, closest = set(), []
    for ds, sp, ip, h in hashes:
        if sp != "train":
            continue
        best = min(((ham(h, h2), ip2) for _, _, ip2, h2 in held), key=lambda t: t[0])
        closest.append((best[0], ip.name, best[1].name))
        if best[0] <= DUP_BITS:
            drop_dup.add(str(ip))
    closest.sort()
    stats = {"photos": {}, "dropped_shared_group": [ip.name for ds, sp, g, ip, lp in ph if sp == "drop_shared_group"],
             "dropped_near_duplicate": sorted(Path(p).name for p in drop_dup), "closest_train_vs_heldout": closest[:8],
             "tiles": {}}
    for ds, sp, g, ip, lp in ph:
        stats["photos"].setdefault(ds, {}).setdefault(sp, 0)
        stats["photos"][ds][sp] += 1
        if sp == "drop_shared_group" or str(ip) in drop_dup:
            continue
        im, m = read(ip, lp)
        stem = f"{ds}_{re.sub(r'[^A-Za-z0-9_-]', '_', ip.stem)}"
        if sp in ("val", "test"):                              # evaluation copies (SUT shrunk to max side 2048)
            s = min(1.0, 2048 / max(im.shape[:2]))
            ei, em = shrink(im, m, s) if s < 1 else (im, m)
            save(EVAL / ("deepcrack" if ds == "deepcrack" else "sut_full") / sp, stem, ei, em, labels=False)
        if sp == "test":
            continue
        st = stats["tiles"].setdefault(sp, {"deepcrack_whole": 0, "sut_pos": 0, "sut_neg": 0, "mosaic": 0})
        if ds == "deepcrack":
            s = TILE / max(im.shape[:2])
            ti, tm = shrink(im, m, s)
            save(TILES / sp, f"bc_{stem}_whole", ti, tm)
            st["deepcrack_whole"] += 1
        else:
            pos, neg = [], []
            short = min(im.shape[:2])
            for target in (512, 1024, 2048):
                si, sm = shrink(im, m, target / short)
                for y, x, ti, tm in cut(si, sm):
                    (pos if (tm > 0).sum() >= MIN_POS else neg).append((f"bc_{stem}_z{target}_{y}_{x}", ti, tm))
            rng.shuffle(neg)
            for name, ti, tm in pos + neg[:int(round(0.5 * len(pos)))]:
                save(TILES / sp, name, ti, tm)
                st["sut_pos" if (tm > 0).sum() >= MIN_POS else "sut_neg"] += 1
    # zoomed-out mosaics: DeepCrack 2x2 + existing train/val data 2x2 and 3x3
    def mosaics(split, items, k, n, tag):
        order = items[:]
        rng.shuffle(order)
        cell = TILE // k
        made = 0
        for gi in range(min(n, len(order) // (k * k))):
            mi = np.zeros((cell * k, cell * k, 3), np.uint8)
            mm = np.zeros((cell * k, cell * k), np.uint8)
            for j, (ip, lp) in enumerate(order[gi * k * k:(gi + 1) * k * k]):
                r, c = divmod(j, k)
                a, b = read(ip, lp)
                mi[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = cv2.resize(a, (cell, cell), interpolation=cv2.INTER_AREA)
                mm[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = (cv2.resize((b > 0).astype(np.float32), (cell, cell),
                                                                                  interpolation=cv2.INTER_AREA) > 0.25) * 255
            save(TILES / split, f"bc_mosaic_{tag}{k}x{k}_{gi}", mi, mm)
            made += 1
        stats["tiles"][split]["mosaic"] += made
    for split in ("train", "val"):
        dc = [(ip, lp) for ds, sp, g, ip, lp in ph if ds == "deepcrack" and sp == split and str(ip) not in drop_dup]
        mosaics(split, dc, 2, 10 ** 6, "deepcrack")
        old = []
        for src in ("yolo_concrete", "ozgenel_tiles"):
            f = MD / src / split
            old += [(p, f / "masks" / p.name) for p in sorted((f / "images").glob("*")) if (f / "masks" / p.name).exists()]
        n = N_MOSAIC if split == "train" else N_MOSAIC // 5
        mosaics(split, old, 2, n, "old")
        mosaics(split, old, 3, n, "old")
    (MD / "yolo_bigcrack.yaml").write_text(
        "# no 'path:' -> Ultralytics uses this file's folder (portable)\n"
        "# concrete big-crack round: concrete2 data (CrackSeg9k walls + Ozgenel) + DeepCrack + SUT-Crack zoom pieces + mosaics\n"
        "train:\n  - yolo_concrete_combined/train/images\n  - bigcrack_tiles/train/images\n"
        "val:\n  - yolo_concrete_combined/val/images\n  - bigcrack_tiles/val/images\nnames:\n  0: crack\n", encoding="utf-8")
    stats["eval_sets"] = {f"{d.parent.name}_{d.name}": len(list((d / "images").glob("*.png")))
                          for d in sorted(EVAL.glob("*/*")) if (d / "images").exists()}
    (TILES / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
