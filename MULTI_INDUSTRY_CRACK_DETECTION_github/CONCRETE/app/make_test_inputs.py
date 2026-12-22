r"""Create test inputs for the CONCRETE web app in results\app_tests\ (the dataset is only read).

All inputs are REAL photos from the concrete Test split (models_data\yolo_concrete\test, CrackSeg9k concrete walls);
nothing synthetic is used as test data.
1. crack_rissbilder.png, crack_rissbilder_2.png - Test images with a clear crack (largest ground-truth crack area).
2. crack_volker.jpg    - a Volker Test image with a crack, saved as .jpg (tests a second file type).
3. no_crack_wall.png   - a Test image of a concrete wall WITHOUT a crack (CrackSeg9k "noncrack", empty mask).
4. test_video_18s.mp4  - 18 s video at 15 fps: slow zoom over 5 of these photos + 3 s of the crack-free wall.
Writes test_inputs.json (which Test image each file came from).
Run:  .\.venv\Scripts\python.exe app\make_test_inputs.py
"""
import json
import shutil
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/app_tests"
TEST = ROOT / "models_data/yolo_concrete/test"


def crack_share(p):
    m = cv2.imread(str(TEST / "masks" / p.name), cv2.IMREAD_GRAYSCALE)
    return float((m > 127).mean()) if m is not None else 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = sorted((TEST / "images").glob("*.png"))
    riss = sorted((p for p in imgs if "_Rissbilder_" in p.name), key=crack_share, reverse=True)
    volk = sorted((p for p in imgs if "_Volker_" in p.name), key=crack_share, reverse=True)
    nonc = [p for p in imgs if "_noncrack_" in p.name and crack_share(p) == 0]
    # pick clear but not extreme examples (the 10th / 30th largest crack area), from different photos
    r1, r2, v1, n1 = riss[10], riss[30], volk[5], nonc[len(nonc) // 2]
    shutil.copyfile(r1, OUT / "crack_rissbilder.png")
    shutil.copyfile(r2, OUT / "crack_rissbilder_2.png")
    cv2.imwrite(str(OUT / "crack_volker.jpg"), cv2.imread(str(v1)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    shutil.copyfile(n1, OUT / "no_crack_wall.png")
    src = {"crack_rissbilder.png": r1.name, "crack_rissbilder_2.png": r2.name, "crack_volker.jpg": v1.name,
           "no_crack_wall.png": n1.name}

    fps, size = 15, (640, 480)
    vid = [r1, riss[50], v1, r2, volk[15], n1]
    src["test_video_18s.mp4"] = [p.name for p in vid]
    w = imageio_ffmpeg.write_frames(str(OUT / "test_video_18s.mp4"), size, fps=fps, codec="libx264",
                                    pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=2, quality=7)
    w.send(None)
    for p in vid:                       # 6 x 3 s = 18 s
        img = cv2.resize(cv2.imread(str(p)), (512, 512))
        n = 3 * fps
        for i in range(n):
            z = 1.0 + 0.25 * i / n      # slow zoom-in
            cw, ch = int(512 / z), int(384 / z)
            x0, y0 = (512 - cw) // 2, (512 - ch) // 2
            frame = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], size, interpolation=cv2.INTER_LINEAR)
            w.send(np.ascontiguousarray(frame[:, :, ::-1]).tobytes())
    w.close()
    (OUT / "test_inputs.json").write_text(json.dumps(src, indent=2), encoding="utf-8")
    print(json.dumps(src, indent=2))


if __name__ == "__main__":
    main()
