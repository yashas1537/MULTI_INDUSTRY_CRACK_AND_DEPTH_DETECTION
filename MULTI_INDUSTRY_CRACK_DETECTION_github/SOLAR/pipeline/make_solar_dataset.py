r"""Re-split the user's Roboflow solar dataset by near-duplicate groups (no copy in two splits) -> YOLO DETECTION set.

Why: about 30 % of the original valid/test images have a near-copy (<= 20 bits of a 256-bit dHash) in train.
How: union-find over ALL 2,188 images with dHash distance <= GROUP_BITS -> groups; groups are assigned 70/15/15
(seeded), balancing the rare classes (Bird Drop, Snow) first. Then a check: no train image within 20 bits of any
val/test image. Polygon labels (about 2 %) are turned into their bounding boxes (detection model).
Images are hard links to the extracted files (no extra space).

Run (untrusted data -> -I):  .\.venv\Scripts\python.exe -I pipeline\make_solar_dataset.py
Writes models_data\yolo_solar\{train,val,test}\{images,labels}, models_data\yolo_solar\data.yaml,
models_data\yolo_solar\split_report.json
"""
import collections
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from check_user_solar import NAMES, SRC, dhash, items  # noqa: E402

OUT = ROOT / "models_data/yolo_solar"
GROUP_BITS = int(os.environ.get("SOLAR_GROUP_BITS", 20))
CHECK_BITS = 20
SHARE = {"train": 0.70, "val": 0.15, "test": 0.15}
RARE_FIRST = ["Bird Drop", "Snow", "Dusty", "Non Defective", "Defective", "Physical Damage"]


def main():
    recs = []
    for sp, ip, labs in items():
        recs.append({"orig": sp, "ip": ip, "labs": labs, "h": dhash(cv2.imread(str(ip)))})
    H = np.stack([r["h"] for r in recs])
    par = list(range(len(recs)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(len(recs)):
        d = np.unpackbits(np.bitwise_xor(H[i + 1:], H[i]), axis=1).sum(1)
        for j in np.nonzero(d <= GROUP_BITS)[0]:
            par[find(i)] = find(i + 1 + int(j))
    groups = collections.defaultdict(list)
    for i in range(len(recs)):
        groups[find(i)].append(i)
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    print(f"groups: {len(groups)}  largest: {sizes[:8]}  singletons: {sum(1 for s in sizes if s == 1)}", flush=True)
    # group key = rarest class it contains -> assign groups class by class to keep shares balanced
    rng = random.Random(0)
    glist = list(groups.values())
    rng.shuffle(glist)

    def key(g):
        cls = {NAMES[c] for i in g for c, _, _ in recs[i]["labs"]}
        return min((RARE_FIRST.index(c) for c in cls), default=len(RARE_FIRST))
    glist.sort(key=key)
    count = {s: 0 for s in SHARE}
    per_key = collections.defaultdict(lambda: {s: 0 for s in SHARE})
    split_of = {}
    for g in glist:
        k = key(g)
        tot = sum(per_key[k].values()) + len(g)
        # split furthest below its target share (within this class key)
        s = min(SHARE, key=lambda s: (per_key[k][s] + 0.0) / tot - SHARE[s])
        per_key[k][s] += len(g)
        count[s] += len(g)
        for i in g:
            split_of[i] = s
    # leakage check
    leaks = 0
    hold = np.array([split_of[i] != "train" for i in range(len(recs))])
    for i in range(len(recs)):
        if split_of[i] == "train":
            d = np.unpackbits(np.bitwise_xor(H[hold], H[i]), axis=1).sum(1)
            leaks += int(d.min() <= CHECK_BITS)
    # write
    rep = {"group_bits": GROUP_BITS, "groups": len(groups), "largest_groups": sizes[:10],
           "images": dict(count), "groups_per_split": dict(collections.Counter(split_of[g[0]] for g in groups.values())),
           "train_images_within_20_bits_of_val_test": leaks, "labels_per_split": {}, "images_per_class_per_split": {},
           "polygons_converted_to_boxes": 0, "original_split_to_new": collections.Counter()}
    for s in SHARE:
        for sub in ("images", "labels"):
            (OUT / s / sub).mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(recs):
        s = split_of[i]
        rep["original_split_to_new"][f"{r['orig']}->{s}"] += 1
        dst = OUT / s / "images" / r["ip"].name
        if not dst.exists():
            os.link(r["ip"], dst)
        lines = []
        for c, k, (x0, y0, x1, y1) in r["labs"]:
            if k == "polygon":
                rep["polygons_converted_to_boxes"] += 1
            x0, y0, x1, y1 = [min(1.0, max(0.0, v)) for v in (x0, y0, x1, y1)]
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                continue
            lines.append(f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
            rep["labels_per_split"].setdefault(s, collections.Counter())[NAMES[c]] += 1
        for c in {NAMES[c] for c, _, _ in r["labs"]}:
            rep["images_per_class_per_split"].setdefault(s, collections.Counter())[c] += 1
        (OUT / s / "labels" / (r["ip"].stem + ".txt")).write_text("\n".join(lines))
    (OUT / "data.yaml").write_text("# no 'path:' -> Ultralytics uses this file's folder (portable)\n"
                                   "# user's Roboflow solar set (CC BY 4.0), re-split by near-duplicate groups\n"
                                   "train: train/images\nval: val/images\ntest: test/images\n"
                                   f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)), encoding="utf-8")
    rep = json.loads(json.dumps(rep, default=dict))
    (OUT / "split_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
