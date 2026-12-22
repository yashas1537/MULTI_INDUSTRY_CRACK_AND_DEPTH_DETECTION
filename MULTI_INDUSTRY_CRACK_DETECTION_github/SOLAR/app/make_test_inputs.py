r"""Create test inputs for the SOLAR web app in results\app_tests\ (the dataset is only read).

All inputs are REAL pictures from the solar TEST split (models_data\yolo_solar\test, the user's own dataset after the
near-duplicate re-split); nothing synthetic is used as test data.
  physical_damage.jpg, defective.png, dusty.png, bird_drop.png, snow.png - one Test picture whose ground truth
      contains that class (largest box of that class; the .jpg tests a second file type)
  no_defect_panel.png - a Test picture whose ground truth has ONLY 'Non Defective' (healthy panel) boxes and where the
      model (at the app confidence) finds no defect -> tests the 'no defect' flow. (Chosen with the model's Test
      predictions: this is only an input for the app test, it is NOT used for any score.)
  test_video_18s.mp4 - 18 s video at 15 fps: slow zoom over the 6 pictures (3 s each).
Run:  .venv\Scripts\python.exe -I app\make_test_inputs.py
"""
import json
import shutil
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/app_tests"
TEST = ROOT / "models_data/yolo_solar/test"
NAMES = ["Bird Drop", "Defective", "Dusty", "Non Defective", "Physical Damage", "Snow"]


def labels(p):
    lb = TEST / "labels" / (p.stem + ".txt")
    out = []
    if lb.exists():
        for line in lb.read_text().split("\n"):
            q = line.split()
            if len(q) == 5:
                out.append((int(q[0]), float(q[3]) * float(q[4])))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "app/config.json").read_text(encoding="utf-8"))
    preds = json.loads((ROOT / "results/solar1_eval/preds_test.json").read_text())
    imgs = sorted((TEST / "images").iterdir())
    src, chosen = {}, []
    for cls, fname in [(4, "physical_damage.jpg"), (1, "defective.png"), (2, "dusty.png"), (0, "bird_drop.png"),
                       (5, "snow.png")]:
        cand = sorted((p for p in imgs if any(c == cls for c, _ in labels(p)) and p not in chosen),
                      key=lambda p: -max(a for c, a in labels(p) if c == cls))
        p = cand[min(len(cand) - 1, len(cand) // 4)]       # clear, but not the most extreme example
        chosen.append(p)
        img = cv2.imread(str(p))
        if fname.endswith(".jpg"):
            cv2.imwrite(str(OUT / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            cv2.imwrite(str(OUT / fname), img)
        src[fname] = p.name
    healthy = [p for p in imgs if labels(p) and all(c == 3 for c, _ in labels(p))
               and not any(q[0] != 3 and q[1] >= cfg["yolo_confidence"] for q in preds[p.name]["pred"])]
    n1 = healthy[len(healthy) // 2]
    cv2.imwrite(str(OUT / "no_defect_panel.png"), cv2.imread(str(n1)))
    src["no_defect_panel.png"] = n1.name
    src["_healthy_candidates"] = len(healthy)

    fps, size = 15, (640, 480)
    vid = chosen + [n1]
    src["test_video_18s.mp4"] = [p.name for p in vid]
    w = imageio_ffmpeg.write_frames(str(OUT / "test_video_18s.mp4"), size, fps=fps, codec="libx264",
                                    pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=2, quality=7)
    w.send(None)
    for p in vid:                       # 6 x 3 s = 18 s
        img = cv2.resize(cv2.imread(str(p)), (640, 640))
        n = 3 * fps
        for i in range(n):
            z = 1.0 + 0.2 * i / n
            cw, ch = int(640 / z), int(480 / z)
            x0, y0 = (640 - cw) // 2, (640 - ch) // 2
            frame = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], size, interpolation=cv2.INTER_LINEAR)
            w.send(np.ascontiguousarray(frame[:, :, ::-1]).tobytes())
    w.close()
    (OUT / "test_inputs.json").write_text(json.dumps(src, indent=2), encoding="utf-8")
    print(json.dumps(src, indent=2))


if __name__ == "__main__":
    main()
