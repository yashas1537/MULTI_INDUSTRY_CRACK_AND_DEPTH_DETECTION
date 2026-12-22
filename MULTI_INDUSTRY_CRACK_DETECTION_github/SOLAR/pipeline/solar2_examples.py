r"""Example sheet of the NEW data (after duplicate removal): 4 training pictures per class with their boxes.
Run: .\.venv\Scripts\python.exe -I pipeline\solar2_examples.py  -> results\solar2_data\examples_new_classes.jpg
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "models_data/yolo_solar2_clean"
OUT = ROOT / "results/solar2_data/examples_new_classes.jpg"
COL = {"Bird Drop": (203, 64, 224), "Defective": (0, 140, 255), "Dusty": (40, 170, 210), "Non Defective": (60, 180, 60),
       "Physical Damage": (40, 40, 230), "Snow": (230, 190, 60), "Electrical Damage": (200, 40, 140)}
T = 300


def main():
    names = yaml.safe_load((D / "data.yaml").read_text(encoding="utf-8"))["names"]
    names = [names[i] for i in sorted(names)]
    files = sorted(set(Path(p) for p in (D / "train.txt").read_text(encoding="utf-8").split() if "solar1__" not in p))
    rng = random.Random(3)
    rng.shuffle(files)
    by_cls = {n: [] for n in names}
    for f in files:
        lab = Path(str(f).replace("\\images\\", "\\labels\\")).with_suffix(".txt")
        rows = [l.split() for l in lab.read_text().split("\n") if l.strip()]
        cls = {names[int(r[0])] for r in rows}
        for c in cls:
            if len(by_cls[c]) < 4:
                by_cls[c].append((f, rows))
        if all(len(v) == 4 for v in by_cls.values()):
            break
    lines = []
    for c in names:
        tiles = []
        for f, rows in by_cls[c]:
            im = cv2.resize(cv2.imread(str(f)), (T, T))
            for r in rows:
                n = names[int(r[0])]
                x, y, w, h = map(float, r[1:5])
                p1, p2 = (int((x - w / 2) * T), int((y - h / 2) * T)), (int((x + w / 2) * T), int((y + h / 2) * T))
                cv2.rectangle(im, p1, p2, COL[n], 2)
                cv2.putText(im, n, (p1[0] + 2, max(12, p1[1] + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
                cv2.putText(im, n, (p1[0] + 2, max(12, p1[1] + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            src = f.name.split("__")[0]
            cv2.rectangle(im, (0, T - 16), (T, T), (30, 30, 30), -1)
            cv2.putText(im, src, (4, T - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(im)
        while len(tiles) < 4:
            tiles.append(np.full((T, T, 3), 255, np.uint8))
        head = np.full((26, 4 * T + 30, 3), 30, np.uint8)
        cv2.putText(head, f"{c}  (new data, train part)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL[c], 2)
        row = np.hstack(sum([[t, np.full((T, 10, 3), 255, np.uint8)] for t in tiles], [])[:-1])
        lines += [head, row]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("saved", OUT)


if __name__ == "__main__":
    sys.exit(main())

