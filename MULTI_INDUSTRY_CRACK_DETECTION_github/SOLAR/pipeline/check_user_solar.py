r"""Check the user's Roboflow solar dataset (read only): sizes, labels per class (boxes vs polygons), images per class,
near-duplicates (256-bit dHash) inside and between the original splits, and an example sheet with crops per class.

Run (untrusted data -> -I):  .\.venv\Scripts\python.exe -I pipeline\check_user_solar.py
Writes models_data\user_solar_check.json and results\data_check\class_examples.png, near_duplicate_examples.png
"""
import collections
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models_data/datasets/user_solar_extract"
OUT = ROOT / "results/data_check"
NAMES = ['Bird Drop', 'Defective', 'Dusty', 'Non Defective', 'Physical Damage', 'Snow']
SPLITS = {"train": "train", "valid": "valid", "test": "test"}


def dhash(im):
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def read_labels(p):
    """[(cls, kind, xyxy normalised)]; kind = box (5 numbers) or polygon (>5)."""
    out = []
    if not p.exists():
        return out
    for ln in p.read_text().split("\n"):
        v = ln.split()
        if len(v) < 5:
            continue
        c, nums = int(v[0]), np.array(v[1:], float)
        if len(nums) == 4:
            x, y, w, h = nums
            out.append((c, "box", (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
        else:
            xy = nums.reshape(-1, 2)
            out.append((c, "polygon", (xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max())))
    return out


def items():
    for sp in SPLITS:
        for ip in sorted((SRC / sp / "images").glob("*.*")):
            yield sp, ip, read_labels(SRC / sp / "labels" / (ip.stem + ".txt"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], []
    st = {"images": collections.Counter(), "sizes": collections.Counter(), "labels": collections.Counter(),
          "kinds": collections.Counter(), "images_per_class": collections.Counter(), "no_label_images": collections.Counter(),
          "classes_per_image": collections.Counter(), "box_area_pct_median": {}}
    areas = collections.defaultdict(list)
    for sp, ip, labs in items():
        im = cv2.imread(str(ip))
        st["images"][sp] += 1
        st["sizes"][f"{im.shape[1]}x{im.shape[0]}"] += 1
        if not labs:
            st["no_label_images"][sp] += 1
        cls = {c for c, _, _ in labs}
        st["classes_per_image"][len(cls)] += 1
        for c in cls:
            st["images_per_class"][NAMES[c]] += 1
        for c, k, b in labs:
            st["labels"][NAMES[c]] += 1
            st["kinds"][k] += 1
            areas[NAMES[c]].append(100 * (b[2] - b[0]) * (b[3] - b[1]))
        rows.append({"split": sp, "image": ip.name, "labels": [(NAMES[c], k, [round(float(v), 4) for v in b]) for c, k, b in labs]})
        hashes.append(dhash(im))
    st["box_area_pct_median"] = {k: round(float(np.median(v)), 1) for k, v in areas.items()}
    H = np.stack(hashes)
    # nearest neighbour in train for every valid/test image + all close pairs (union-find groups)
    tr = np.array([r["split"] == "train" for r in rows])
    near = {}
    for thr in (5, 10, 15, 20):
        near[thr] = collections.Counter()
    pairs10 = []
    for i, r in enumerate(rows):
        d = np.unpackbits(np.bitwise_xor(H, H[i]), axis=1).sum(1)
        d[i] = 999
        if r["split"] != "train":
            m = int(d[tr].min())
            for thr in near:
                if m <= thr:
                    near[thr][r["split"]] += 1
        for j in np.nonzero(d[i + 1:] <= 10)[0]:
            pairs10.append((i, i + 1 + int(j), int(d[i + 1 + j])))
    st["valid_test_with_train_near_duplicate"] = {f"<= {t} bits": dict(c) for t, c in near.items()}
    st["pairs_le10_bits"] = len(pairs10)
    res = {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in st.items()}
    (ROOT / "models_data/user_solar_check.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=1))
    print(json.dumps(res, indent=1))
    # example sheet: 6 crops per class (with 15 % margin), labelled
    rng = random.Random(0)
    per = collections.defaultdict(list)
    for r in rows:
        for c, k, b in r["labels"]:
            per[c].append((r, k, b))
    sheet = []
    for c in NAMES:
        cand = per[c][:]
        rng.shuffle(cand)
        cells = []
        for r, k, b in cand[:6]:
            im = cv2.imread(str(SRC / r["split"] / "images" / r["image"]))
            h, w = im.shape[:2]
            x0, y0, x1, y1 = b
            mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
            crop = im[max(0, int((y0 - my) * h)):int(min(1, y1 + my) * h), max(0, int((x0 - mx) * w)):int(min(1, x1 + mx) * w)]
            if crop.size == 0:
                crop = im
            crop = cv2.resize(crop, (200, 200))
            cv2.rectangle(crop, (0, 0), (199, 199), (0, 0, 255) if k == "polygon" else (0, 200, 0), 2)
            cells.append(crop)
        while len(cells) < 6:
            cells.append(np.full((200, 200, 3), 255, np.uint8))
        lab = np.full((200, 220, 3), 255, np.uint8)
        cv2.putText(lab, c, (6, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2)
        cv2.putText(lab, f"{st['labels'][c]} labels", (6, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)
        sheet.append(np.hstack([lab] + cells))
    cv2.imwrite(str(OUT / "class_examples.png"), np.vstack(sheet))
    # near-duplicate examples (train vs valid/test)
    cross = [(i, j, d) for i, j, d in pairs10 if (rows[i]["split"] == "train") != (rows[j]["split"] == "train")]
    rng.shuffle(cross)
    cells = []
    for i, j, d in cross[:6]:
        a = cv2.resize(cv2.imread(str(SRC / rows[i]["split"] / "images" / rows[i]["image"])), (220, 220))
        b = cv2.resize(cv2.imread(str(SRC / rows[j]["split"] / "images" / rows[j]["image"])), (220, 220))
        pair = np.hstack([a, np.full((220, 6, 3), 255, np.uint8), b])
        bar = np.full((26, pair.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{rows[i]['split']} vs {rows[j]['split']}: {d} bits apart", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cells.append(np.vstack([bar, pair]))
    if cells:
        cv2.imwrite(str(OUT / "near_duplicate_examples.png"), np.vstack([np.hstack(cells[k:k + 2]) for k in range(0, len(cells) - 1, 2)]))


if __name__ == "__main__":
    main()
