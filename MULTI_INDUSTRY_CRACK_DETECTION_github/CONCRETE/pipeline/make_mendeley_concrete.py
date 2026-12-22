r"""CONCRETE data for the concrete4 round: DamSegment, MDMCS (HRCDS) and RC1841 - CRACK class only.

Licences (checked 14 Dec 2026): all three CC BY 4.0 (Mendeley Data). Spalling / corrosion / other classes are NOT used,
and pictures without any crack label are not used (spalling-only pictures are skipped).

Filters (user's instructions, 14 Dec 2026)
  * every new picture within 20 bits (256-bit dHash) of ANY existing concrete picture (CrackSeg9k, Ozgenel, DeepCrack,
    SUT-Crack - all splits, so also all old test sets) is dropped
  * RC1841: all 227x227 pictures dropped (crops of other public sets, e.g. Ozgenel); pictures within 20 bits of a
    DamSegment or MDMCS picture dropped; pictures whose crack label covers > 30 % of the picture dropped
  * any TRAIN picture within 20 bits of a new VAL/TEST picture is dropped (no leakage)
Splits
  * MDMCS: the authors' train / val / test
  * DamSegment, RC1841: near-identical pictures (<= 10 bits) grouped, then 70/15/15 by group (seeded; DamSegment per
    Easy/Medium/Hard subset)
Outputs (models_data\)
  newcon_eval\{damsegment,mdmcs,rc1841}\{val,test}\{images,masks}   test pictures (max side 2048)
  mendeley_tiles\{train,val}\{images,masks,labels}                    training pictures: whole picture (max side 1280)
       + for pictures with short side >= 700: the 4 quarter pieces that contain crack (zoomed in)
  mendeley_tiles\stats.json
  yolo_concrete4.yaml = concrete3 data + CrackSeg9k train listed a 2nd time + mendeley_tiles

Run:  .\.venv\Scripts\python.exe -I pipeline\make_mendeley_concrete.py
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from check_mendeley_concrete import CRACK, DS, dhash, existing, items, poly_mask  # noqa: E402
from make_bigcrack_concrete import save, shrink  # noqa: E402

MD = ROOT / "models_data"
EVAL = MD / "newcon_eval"
TILES = MD / "mendeley_tiles"
DUP_BITS = 20
GROUP_BITS = 10
MAX_AREA = 0.30
MIN_POS = 20
PRIORITY = {"damsegment": 0, "mdmcs": 1, "rc1841": 2}


def bits(H, h):
    return np.unpackbits(np.bitwise_xor(H, h), axis=1).sum(1)


def groups(hs):
    """union-find over pictures within GROUP_BITS -> group id per picture"""
    par = list(range(len(hs)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    H = np.stack(hs)
    for i in range(len(hs)):
        for j in np.nonzero(bits(H[i + 1:], H[i]) <= GROUP_BITS)[0]:
            par[find(i)] = find(i + 1 + int(j))
    return [find(i) for i in range(len(hs))]


def main():
    rng = random.Random(0)
    st = {"skipped": {}, "kept": {}, "train_pieces": {}, "dropped_examples": {}}

    def skip(ds, why, name):
        st["skipped"].setdefault(ds, {}).setdefault(why, 0)
        st["skipped"][ds][why] += 1
        st["dropped_examples"].setdefault(f"{ds}:{why}", [])
        if len(st["dropped_examples"][f"{ds}:{why}"]) < 5:
            st["dropped_examples"][f"{ds}:{why}"].append(name)

    old = existing()
    OLD = np.stack([h for _, h in old])
    print("existing pictures hashed:", len(old), flush=True)
    recs = []
    for ds, sub, ip, shapes in items():
        if ip is None or not ip.exists():
            skip(ds, "missing_image", str(ip))
            continue
        im = cv2.imread(str(ip))
        if im is None:
            skip(ds, "unreadable", ip.name)
            continue
        cm = poly_mask(im.shape[:2], [p for l, p in shapes if l in CRACK[ds]])
        if not (cm > 0).any():
            skip(ds, "no_crack_label (spalling-only / other damage / empty)", ip.name)
            continue
        if ds == "rc1841" and im.shape[:2] == (227, 227):
            skip(ds, "227x227_crop", ip.name)
            continue
        area = float((cm > 0).mean())
        if ds == "rc1841" and area > MAX_AREA:
            skip(ds, "crack_label_over_30pct", ip.name)
            continue
        h = dhash(im)
        if int(bits(OLD, h).min()) <= DUP_BITS:
            skip(ds, "near_duplicate_of_existing_data", ip.name)
            continue
        recs.append({"ds": ds, "sub": sub, "ip": ip, "h": h, "area": area, "shape": im.shape[:2], "name": ip.stem})
    print("candidates after per-picture filters:", len(recs), flush=True)
    # cross-dataset duplicates: keep the higher-priority dataset (DamSegment > MDMCS > RC1841)
    recs.sort(key=lambda r: PRIORITY[r["ds"]])
    kept = []
    for r in recs:
        if kept:
            other = [k for k in kept if k["ds"] != r["ds"]]
            if other and int(bits(np.stack([k["h"] for k in other]), r["h"]).min()) <= DUP_BITS:
                skip(r["ds"], "near_duplicate_of_other_new_dataset", r["name"])
                continue
        kept.append(r)
    # splits
    for ds in ("damsegment", "rc1841"):
        rr = [r for r in kept if r["ds"] == ds]
        for sub in sorted({r["sub"] for r in rr}):
            part = [r for r in rr if r["sub"] == sub]
            gid = groups([r["h"] for r in part])
            ug = sorted(set(gid))
            rng.shuffle(ug)
            n = len(ug)
            gsplit = {g: ("test" if i < round(0.15 * n) else "val" if i < round(0.30 * n) else "train") for i, g in enumerate(ug)}
            for r, g in zip(part, gid):
                r["split"] = gsplit[g]
    for r in kept:
        if r["ds"] == "mdmcs":
            r["split"] = r["sub"]
    held = [r for r in kept if r["split"] in ("val", "test")]
    HH = np.stack([r["h"] for r in held])
    final = []
    for r in kept:
        if r["split"] == "train" and int(bits(HH, r["h"]).min()) <= DUP_BITS:
            skip(r["ds"], "train_near_duplicate_of_new_val_test", r["name"])
            continue
        final.append(r)
    # write
    lookup = {(d, s, str(i)): sh for d, s, i, sh in items() if i is not None}
    for r in final:
        ds, sp = r["ds"], r["split"]
        st["kept"].setdefault(ds, {}).setdefault(sp, 0)
        st["kept"][ds][sp] += 1
        im = cv2.imread(str(r["ip"]))
        m = poly_mask(im.shape[:2], [p for l, p in lookup[(ds, r["sub"], str(r["ip"]))] if l in CRACK[ds]])
        stem = f"{ds}_{r['sub']}_{''.join(c if c.isalnum() or c in '-_' else '_' for c in r['name'])}"
        if sp in ("val", "test"):
            s = min(1.0, 2048 / max(im.shape[:2]))
            ei, em = shrink(im, m, s) if s < 1 else (im, m)
            save(EVAL / ds / sp, stem, ei, em, labels=False)
        if sp == "test":
            continue
        cnt = st["train_pieces"].setdefault(sp, {}).setdefault(ds, {"whole": 0, "quarter": 0})
        s = min(1.0, 1280 / max(im.shape[:2]))
        wi, wm = shrink(im, m, s) if s < 1 else (im, m)
        save(TILES / sp, f"mc_{stem}_whole", wi, wm)
        cnt["whole"] += 1
        h, w = im.shape[:2]
        if min(h, w) >= 700:
            for qy in (0, 1):
                for qx in (0, 1):
                    qi = im[qy * h // 2:(qy + 1) * h // 2, qx * w // 2:(qx + 1) * w // 2]
                    qm = m[qy * h // 2:(qy + 1) * h // 2, qx * w // 2:(qx + 1) * w // 2]
                    if (qm > 0).sum() < MIN_POS:
                        continue
                    s = min(1.0, 1280 / max(qi.shape[:2]))
                    qi, qm = shrink(qi, qm, s) if s < 1 else (qi, qm)
                    save(TILES / sp, f"mc_{stem}_q{qy}{qx}", qi, qm)
                    cnt["quarter"] += 1
    (MD / "yolo_concrete4.yaml").write_text(
        "# no 'path:' -> Ultralytics uses this file's folder (portable)\n"
        "# concrete4 round: concrete3 data + CrackSeg9k train listed a 2nd time (thin wall cracks) + DamSegment/MDMCS/RC1841 crack\n"
        "train:\n  - yolo_concrete_combined/train/images\n  - bigcrack_tiles/train/images\n  - yolo_concrete/train/images\n"
        "  - mendeley_tiles/train/images\n"
        "val:\n  - yolo_concrete_combined/val/images\n  - bigcrack_tiles/val/images\n  - mendeley_tiles/val/images\n"
        "names:\n  0: crack\n", encoding="utf-8")
    st["eval_sets"] = {f"{d.parent.name}_{d.name}": len(list((d / "images").glob("*.png")))
                       for d in sorted(EVAL.glob("*/*")) if (d / "images").exists()}
    st["tile_counts"] = {sp: len(list((TILES / sp / "images").glob("*.png"))) for sp in ("train", "val")}
    (TILES / "stats.json").write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
