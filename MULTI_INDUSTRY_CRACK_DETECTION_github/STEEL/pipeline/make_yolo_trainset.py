r"""Make a YOLO-format COPY of the Train and Validation splits for (optional) fine-tuning.

The original DATASET folder is only read, never changed. The copy goes to D: (C: is almost full):
    models_data\yolo_trainval\{train,val}\{images,labels} + data.yaml
Masks -> polygons with the same code as Part 1 (one polygon per white region, regions < 10 px ignored).
Run:  .\.venv\Scripts\python.exe pipeline\make_yolo_trainset.py
"""
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from part1_yolo_eval import ROOT, mask_to_polygons  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "models_data" / "yolo_trainval"


def convert(split, name):
    (OUT / name / "images").mkdir(parents=True, exist_ok=True)
    (OUT / name / "labels").mkdir(parents=True, exist_ok=True)
    n_obj = 0
    imgs = sorted((ROOT / f"DATASET/{split}/images").glob("*.png"))
    for img in imgs:
        dst = OUT / name / "images" / img.name
        if not dst.exists():
            shutil.copy2(img, dst)
        polys = mask_to_polygons(cv2.imread(str(ROOT / f"DATASET/{split}/masks" / img.name), cv2.IMREAD_GRAYSCALE))
        n_obj += len(polys)
        (OUT / name / "labels" / (img.stem + ".txt")).write_text(
            "\n".join("0 " + " ".join(f"{v:.6f}" for v in p.flatten()) for p in polys))
    print(f"{split}: {len(imgs)} images, {n_obj} crack polygons")


def main():
    convert("Train", "train")
    convert("Validation", "val")
    yaml = OUT / "data.yaml"
    yaml.write_text(f"# no 'path:' -> Ultralytics uses this file's folder (portable)\ntrain: train/images\nval: val/images\nnames:\n  0: crack\n")
    print("Wrote", yaml)


if __name__ == "__main__":
    main()
