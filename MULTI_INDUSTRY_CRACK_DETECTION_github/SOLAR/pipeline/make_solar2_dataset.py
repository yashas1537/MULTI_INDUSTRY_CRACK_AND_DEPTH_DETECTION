r"""Build the solar2 training set: solar1 data (unchanged splits) + 6 new CC BY 4.0 Roboflow sets, with strict
near-duplicate removal.

Rules (user, 14 Dec 2026):
* solar1 TEST (328) and VALIDATION (329) stay exactly as they are.
* Every new picture that is a near-copy of ANY solar1 val/test picture is dropped (also flipped / rotated copies,
  because Roboflow exports contain flipped / rotated augmentations). Near-copies of solar1 TRAIN pictures are
  dropped too (they would add nothing new). Whole groups are dropped together.
* Near-copies are grouped (union-find: dHash <= 20 of 256 bits, any of 6 flips/rotations, plus the same Roboflow
  source name "<name>.rf.<hash>") so no copy lands in two splits. New groups -> 80 % train / 10 % val / 10 % test,
  per dataset. New test parts = extra test sets per dataset.
* "Electrical Damage": class 7 if >= 300 boxes remain (counted once per original source picture), else -> Defective.
* Bird Drop and Snow train pictures are listed twice in train.txt (extra weight).

Run (untrusted data -> -I): .\.venv\Scripts\python.exe -I pipeline\make_solar2_dataset.py
Writes models_data\yolo_solar2\ (hard links + labels + *.txt lists + data yamls) and results\solar2_data\ .
"""
import collections
import json
import os
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "models_data/datasets"
OLD = ROOT / "models_data/yolo_solar"
OUT = ROOT / "models_data/yolo_solar2_clean"   # first build (with dfs mosaics) = models_data/yolo_solar2, not used
REP = ROOT / "results/solar2_data"
BITS = 20
NAMES6 = ['Bird Drop', 'Defective', 'Dusty', 'Non Defective', 'Physical Damage', 'Snow']
ELEC = "Electrical Damage"
SOURCES = {  # short -> (title, Roboflow URL)
    "dfs": ("Detection for defects in solar panels v10", "https://universe.roboflow.com/defects-kgig6/detection-for-defects-in-solar-panels"),
    "pvfaults": ("pv_faults_yolo v1", "https://universe.roboflow.com/superfly/pv_faults_yolo"),
    "cracks": ("Solar Panel Cracks v1", "https://universe.roboflow.com/ali-rwfnz/solar-panel-cracks"),
    "damage": ("Solar Panel Damage Detection v4", "https://universe.roboflow.com/solar-panel-damage-classification-crto7/solar-panel-damage-detection-7o9c4"),
    "fault": ("Solar Panel Fault Dataset v1", "https://universe.roboflow.com/yolo-fisdp/solar-panel-fault-dataset-nzzte"),
    "birddrop": ("Bird Drop Detection v1", "https://universe.roboflow.com/research-smnje/bird-drop-detection-aiuff"),
}
MAP = {"bird-drop": "Bird Drop", "bird drop": "Bird Drop", "clean": "Non Defective", "non defective": "Non Defective",
       "non-defective": "Non Defective", "dusty": "Dusty", "dust": "Dusty", "electrical-damage": ELEC,
       "electrical damage": ELEC, "physical-damage": "Physical Damage", "physical damage": "Physical Damage",
       "cassure": "Physical Damage", "snow-covered": "Snow", "snow": "Snow", "defective": "Defective",
       "ground": None, "water": None, "solar-panel": None}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RARE_FIRST = ["Bird Drop", "Snow", ELEC, "Dusty", "Physical Damage", "Non Defective", "Defective"]


def dhash_variants(im):
    """6 x 32-byte dHash: original, h-flip, v-flip, rot180, rot90, rot270."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    out = []
    for v in (g, cv2.flip(g, 1), cv2.flip(g, 0), cv2.rotate(g, cv2.ROTATE_180),
              cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(g, cv2.ROTATE_90_COUNTERCLOCKWISE)):
        s = cv2.resize(v, (17, 16), interpolation=cv2.INTER_AREA)
        out.append(np.packbits((s[:, 1:] > s[:, :-1]).ravel()))
    return np.stack(out)  # (6, 32) uint8


def to_u64(a):
    return np.ascontiguousarray(a).view(np.uint64)  # (..., 4)


def read_boxes(p, names):
    """-> list of (class name, x0, y0, x1, y1) normalised; polygons -> their box."""
    out = []
    if not p.exists():
        return out
    for ln in p.read_text(errors="replace").split("\n"):
        v = ln.split()
        if len(v) < 5:
            continue
        nums = np.array(v[1:], float)
        if len(nums) == 4:
            x, y, w, h = nums
            b = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        else:
            xy = nums[: len(nums) // 2 * 2].reshape(-1, 2)
            b = (xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max())
        b = tuple(min(1.0, max(0.0, float(t))) for t in b)
        if b[2] - b[0] <= 0 or b[3] - b[1] <= 0:
            continue
        out.append((names[int(v[0])], *b))
    return out


def load_names(folder):
    y = yaml.safe_load((folder / "data.yaml").read_text(encoding="utf-8", errors="replace"))
    n = y["names"]
    return [n[i] for i in sorted(n)] if isinstance(n, dict) else list(n)


def main():
    REP.mkdir(parents=True, exist_ok=True)
    recs = []
    # solar1 data (already 6 classes; splits fixed)
    for sp in ("train", "val", "test"):
        for ip in sorted((OLD / sp / "images").iterdir()):
            labs = read_boxes(OLD / sp / "labels" / (ip.stem + ".txt"), NAMES6)
            recs.append({"src": "solar1", "split1": sp, "ip": ip, "labs": labs, "base": f"solar1:{ip.stem}"})
    n_old = len(recs)
    unmapped = collections.Counter()
    skipped_mosaic = 0
    for short in SOURCES:
        root = DS / f"{short}_extract"
        names = load_names(root)
        for ip in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and p.parent.name == "images"):
            if short == "dfs" and ip.parent.parent.name == "train":
                skipped_mosaic += 1   # dfs train = uploaded 4-tile mosaics of zoomed crops -> not used
                continue
            raw = read_boxes(ip.parent.parent / "labels" / (ip.stem + ".txt"), names)
            labs = []
            for c, *b in raw:
                k = c.strip().lower()
                if k not in MAP:
                    unmapped[f"{short}:{c}"] += 1
                    continue
                if MAP[k]:
                    labs.append((MAP[k], *b))
            base = ip.name.split(".rf.")[0]
            recs.append({"src": short, "split1": None, "ip": ip, "labs": labs, "base": f"{short}:{base}",
                         "orig_split": ip.parent.parent.name})
    if unmapped:
        print("UNMAPPED class names:", dict(unmapped))
    print(f"pictures: solar1 {n_old}, new {len(recs) - n_old}", flush=True)

    # hashes
    V = np.zeros((len(recs), 6, 32), np.uint8)
    for i, r in enumerate(recs):
        im = cv2.imread(str(r["ip"]))
        if im is None:
            r["bad"] = True
            continue
        V[i] = dhash_variants(im)
        if i % 3000 == 0:
            print(f"  hashed {i}", flush=True)
    H0 = to_u64(V[:, 0])                      # (N, 4)
    HV = to_u64(V.reshape(-1, 32))            # (6N, 4)

    par = list(range(len(recs)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            par[a] = b
    # same Roboflow source picture -> same group
    first = {}
    for i, r in enumerate(recs):
        if r["base"] in first:
            union(i, first[r["base"]])
        else:
            first[r["base"]] = i
    # near-copies (any flip/rotation of j vs original of i)
    N = len(recs)
    CH = 48
    pairs = 0
    for s in range(0, N, CH):
        a = H0[s:s + CH]                                   # (c, 4)
        d = np.bitwise_count(a[:, None, :] ^ HV[None, :, :]).sum(-1, dtype=np.int32)  # (c, 6N)
        d = d.reshape(len(a), N, 6).min(-1)
        ii, jj = np.nonzero(d <= BITS)
        for x, j in zip(ii, jj):
            i = s + int(x)
            if i != j:
                union(i, int(j))
                pairs += 1
        if s % (CH * 60) == 0:
            print(f"  compared {s}/{N}", flush=True)
    groups = collections.defaultdict(list)
    for i in range(N):
        groups[find(i)].append(i)
    print(f"near-copy links: {pairs}; groups: {len(groups)}", flush=True)

    # decide each new picture
    status = {}
    for g in groups.values():
        old_splits = {recs[i]["split1"] for i in g if recs[i]["src"] == "solar1"}
        for i in g:
            r = recs[i]
            if r["src"] == "solar1":
                status[i] = r["split1"]
            elif r.get("bad"):
                status[i] = "unreadable"
            elif old_splits & {"val", "test"}:
                status[i] = "drop_dup_of_solar1_val_test"
            elif "train" in old_splits:
                status[i] = "drop_copy_of_solar1_train"
            else:
                status[i] = "new"
    # empty-label new pictures (only ground / water / panel labels) -> dropped
    for i, r in enumerate(recs):
        if status[i] == "new" and not r["labs"]:
            status[i] = "drop_no_usable_label"

    # Electrical Damage decision: boxes counted once per original source picture (base)
    elec_unique = {}
    elec_total = 0
    for i, r in enumerate(recs):
        if status[i] == "new":
            n = sum(1 for l in r["labs"] if l[0] == ELEC)
            elec_total += n
            if n:
                elec_unique[r["base"]] = max(elec_unique.get(r["base"], 0), n)
    elec_u = sum(elec_unique.values())
    add7 = elec_u >= 300
    names = NAMES6 + ([ELEC] if add7 else [])
    print(f"Electrical Damage boxes after duplicate removal: {elec_total} (all copies), {elec_u} (once per source "
          f"picture) -> {'CLASS 7' if add7 else 'mapped to Defective'}", flush=True)

    def final_labs(r):
        return [((ELEC if add7 else "Defective") if c == ELEC else c, *b) for c, *b in r["labs"]]

    # split new groups per source: 80/10/10 by group, rare classes first
    rng = random.Random(0)
    share = {"train": 0.8, "val": 0.1, "test": 0.1}
    new_groups = collections.defaultdict(list)       # src -> list of groups (indices with status new)
    for g in groups.values():
        mem = [i for i in g if status[i] == "new"]
        if mem:
            by_src = collections.defaultdict(list)
            for i in mem:
                by_src[recs[i]["src"]].append(i)
            # a group may span sources: keep it together, file it under its largest source
            src = max(by_src, key=lambda s: len(by_src[s]))
            new_groups[src].append(mem)
    for src, gl in new_groups.items():
        rng.shuffle(gl)

        def key(g):
            cls = {l[0] for i in g for l in final_labs(recs[i])}
            return min((RARE_FIRST.index(c) for c in cls if c in RARE_FIRST), default=len(RARE_FIRST))
        gl.sort(key=key)
        per_key = collections.defaultdict(lambda: {s: 0 for s in share})
        for g in gl:
            k = key(g)
            tot = sum(per_key[k].values()) + len(g)
            s = min(share, key=lambda s: per_key[k][s] / tot - share[s])
            per_key[k][s] += len(g)
            for i in g:
                status[i] = f"new_{s}"
                recs[i]["filed_src"] = src

    # leakage check: no train picture within BITS (any flip/rotation) of any val/test picture
    # solar1's own split (made without flip/rotation check) has flipped/rotated copies across its fixed splits.
    # solar1 val/test stay unchanged -> such solar1 TRAIN pictures are left out of solar2 training, and the
    # solar1 TEST pictures that have such a copy in solar1 train are listed (fair "clean" sub-test).
    old_tr = [i for i in range(N) if status[i] == "train"]
    old_ho = [i for i in range(N) if status[i] in ("val", "test")]
    HVo = to_u64(V[old_ho].reshape(-1, 32))
    dirty_test = set()
    for i in old_tr:
        d = np.bitwise_count(H0[i][None, :] ^ HVo).sum(-1).reshape(len(old_ho), 6).min(-1)
        hit = np.nonzero(d <= BITS)[0]
        if len(hit):
            status[i] = "solar1_train_flipcopy_of_val_test"
            dirty_test.update(old_ho[k] for k in hit if status[old_ho[k]] == "test")
    print(f"solar1 train pictures left out (flip/rotated copy of solar1 val/test): "
          f"{sum(1 for i in old_tr if status[i] != 'train')}; solar1 test pictures with such a copy: {len(dirty_test)}",
          flush=True)
    tr = [i for i in range(N) if status[i] in ("train", "new_train")]
    ho = [i for i in range(N) if status[i] in ("val", "test", "new_val", "new_test")]
    HVho = to_u64(V[ho].reshape(-1, 32))
    leaks = 0
    for s in range(0, len(tr), CH):
        a = H0[tr[s:s + CH]]
        d = np.bitwise_count(a[:, None, :] ^ HVho[None]).sum(-1, dtype=np.int32).min(-1)
        leaks += int((d <= BITS).sum())
    print(f"leak check: train pictures within {BITS} bits of a val/test picture: {leaks}", flush=True)

    # write
    for sub in ("images", "labels"):
        for sp in ("train", "val", "test"):
            (OUT / sp / sub).mkdir(parents=True, exist_ok=True)
    lists = collections.defaultdict(list)
    boxes = collections.defaultdict(collections.Counter)      # split-key -> class -> boxes
    pics = collections.defaultdict(collections.Counter)       # split-key -> class -> pictures
    per_src = collections.defaultdict(collections.Counter)
    for i, r in enumerate(recs):
        st = status[i]
        per_src[r["src"]][st] += 1
        if st in ("train", "val", "test"):
            sp, key_ = st, ("test_old" if st == "test" else st)
            labs = r["labs"]
        elif st.startswith("new_"):
            sp = st[4:]
            key_ = f"test_{r['filed_src']}" if sp == "test" else sp
            labs = final_labs(r)
        else:
            continue
        name = f"{r['src']}__{r['ip'].name}"
        dst = OUT / sp / "images" / name
        if not dst.exists():
            os.link(r["ip"], dst)
        (OUT / sp / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(
            f"{names.index(c)} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
            for c, x0, y0, x1, y1 in labs))
        p = str(dst)
        cls = {l[0] for l in labs}
        lists[key_].append(p)
        if key_ == "test_old" and i not in dirty_test:
            lists["test_old_clean"].append(p)
        if key_ == "train" and cls & {"Bird Drop", "Snow"}:
            lists["train"].append(p)            # extra weight: listed twice
        for c, *_ in labs:
            boxes[key_][c] += 1
        for c in cls:
            pics[key_][c] += 1
        if key_.startswith("test_") and key_ != "test_old":
            lists["test_new_all"].append(p)
            for c, *_ in labs:
                boxes["test_new_all"][c] += 1
    for k, v in lists.items():
        (OUT / f"{k}.txt").write_text("\n".join(v) + "\n", encoding="utf-8")
    head = ("# solar2 data: solar1 splits unchanged + 6 new Roboflow sets (CC BY 4.0), near-copies removed\n"
            "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    (OUT / "data.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test_old.txt\n" + head,
                                   encoding="utf-8")
    for k in lists:
        if k.startswith("test_"):
            (OUT / f"data_{k}.yaml").write_text(
                f"path: {OUT.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: {k}.txt\n" + head, encoding="utf-8")
    rep = {"bits": BITS, "names": names, "electrical": {"boxes_all_copies": elec_total, "boxes_once_per_source_picture": elec_u,
                                                         "decision": "class 7" if add7 else "mapped to Defective"},
           "dfs_train_mosaics_not_used": skipped_mosaic, "leaks": leaks, "solar1_test_with_flipcopy_in_solar1_train": len(dirty_test), "per_source": {k: dict(v) for k, v in per_src.items()},
           "list_lengths": {k: len(v) for k, v in lists.items()},
           "unique_train_pictures": len(set(lists["train"])),
           "boxes": {k: dict(v) for k, v in boxes.items()}, "pictures_per_class": {k: dict(v) for k, v in pics.items()},
           "sources": {k: {"title": t, "url": u, "licence": "CC BY 4.0"} for k, (t, u) in SOURCES.items()}}
    (REP / "dataset_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
