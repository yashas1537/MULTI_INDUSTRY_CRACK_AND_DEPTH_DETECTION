r"""Create test inputs for the web app in results\app_tests\ (the original DATASET is only read).

1. no_crack_crop.png - a crack-free square cut from a Test image (checked with the ground-truth mask), enlarged.
2. test_video_18s.mp4 - 18 s video at 15 fps made from Test images with a slow zoom (a "camera" moving over
   steel), including 3 s of the crack-free crop.
3. a copy of image 000001 saved as .jpg (to test a different file type).
Run:  .\.venv\Scripts\python.exe app\make_test_inputs.py
"""
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/app_tests"
TEST = ROOT / "DATASET/Test"


def crack_free_crop(size=200):
    for p in sorted((TEST / "masks").glob("*.png")):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        img = cv2.imread(str(TEST / "images" / p.name))
        # look for a window with no crack pixels and some texture (not plain black)
        dil = cv2.dilate(m, np.ones((25, 25), np.uint8))
        for y in range(0, m.shape[0] - size, 32):
            for x in range(0, m.shape[1] - size, 32):
                if dil[y:y + size, x:x + size].max() == 0:
                    crop = img[y:y + size, x:x + size]
                    if 40 < crop.mean() < 215 and crop.std() > 8:
                        return cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC), f"{p.name} @({x},{y})"
    raise RuntimeError("no crack-free crop found")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    crop, where = crack_free_crop()
    cv2.imwrite(str(OUT / "no_crack_crop.png"), crop)
    cv2.imwrite(str(OUT / "test_000265.jpg"), cv2.imread(str(TEST / "images/000265.png")), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("no-crack crop from", where)

    fps, size = 15, (640, 480)
    clips = [cv2.imread(str(TEST / "images" / f"{n:06d}.png")) for n in (1, 120, 265, 397, 450)] + [crop]
    secs = [3, 3, 3, 3, 3, 3]           # 18 s
    w = imageio_ffmpeg.write_frames(str(OUT / "test_video_18s.mp4"), size, fps=fps, codec="libx264",
                                    pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=2, quality=7)
    w.send(None)
    for img, s in zip(clips, secs):
        img = cv2.resize(img, (512, 512))
        n = s * fps
        for i in range(n):
            z = 1.0 + 0.25 * i / n                      # slow zoom-in
            cw, ch = int(512 / z), int(384 / z)
            x0, y0 = (512 - cw) // 2, (512 - ch) // 2
            frame = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], size, interpolation=cv2.INTER_LINEAR)
            w.send(np.ascontiguousarray(frame[:, :, ::-1]).tobytes())
    w.close()
    print("video written:", OUT / "test_video_18s.mp4")


if __name__ == "__main__":
    main()
