r"""PART 2 - Depth Pro on one Test image + depth statistics inside the YOLO crack area.

Run:  .\.venv\Scripts\python.exe pipeline\part2_depth.py [image_path]
Outputs (results\depth\): colour depth map, raw depth (.npy, metres), crack overlay, depth_stats.json
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEPTH_NOTE, ROOT, crack_depth_stats, depth_colour_image, overlay_image,  # noqa: E402
                    run_depth_pro, run_yolo)

OUT = ROOT / "results/depth"


def main():
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "DATASET/Test/images/000001.png"
    OUT.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem

    print("1) YOLO crack mask ...")
    mask, yolo = run_yolo(img_path)
    print(f"   {yolo['crack_count']} cracks, {yolo['crack_pixels']} px ({yolo['crack_area_percent']}%)")

    print("2) Depth Pro (loaded directly from BACKUPS\\depth_pro.pt) ...")
    t = time.time()
    depth, dinfo = run_depth_pro(img_path)
    dinfo["seconds"] = round(time.time() - t, 1)
    print("  ", dinfo)

    np.save(OUT / f"{stem}_depth_metres.npy", depth.astype(np.float32))
    cv2.imwrite(str(OUT / f"{stem}_depth_colour.png"), depth_colour_image(depth, mask))
    cv2.imwrite(str(OUT / f"{stem}_crack_overlay.png"), overlay_image(cv2.imread(str(img_path)), mask))

    stats = crack_depth_stats(depth, mask)
    result = {"image": str(img_path.relative_to(ROOT)) if img_path.is_relative_to(ROOT) else str(img_path),
              "depth_model": "Apple Depth Pro (BACKUPS\\depth_pro.pt)", "run": dinfo,
              "yolo": {k: yolo[k] for k in ("crack_count", "crack_pixels", "crack_area_percent")},
              "depth_statistics": stats, "IMPORTANT_LIMITATION": DEPTH_NOTE}
    (OUT / f"{stem}_depth_stats.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
