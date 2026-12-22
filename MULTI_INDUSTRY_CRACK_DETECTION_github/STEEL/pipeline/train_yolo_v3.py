r"""Experiment 3+: train a NEW crack model to try to beat the protected one.

Ideas tested (the protected checkpoint is only READ / copied, never changed):
  * bigger image size (1024 instead of 640) -> finer crack masks (YOLO masks are 1/4 of the input size)
  * bigger model (YOLO11s-seg, COCO-pretrained) instead of nano
Training logs go to models_data\runs\<name>; best model is copied to
PROJECT\STEEL_CRACK_AI\checkpoints\<name>\<name>_best.pt

Examples:
  python pipeline\train_yolo_v3.py --name t_n1024 --start protected --imgsz 1024 --batch 8 --time-test
  python pipeline\train_yolo_v3.py --name experiment3 --start yolo11s-seg.pt --imgsz 1024 --batch 4 --epochs 60
Then measure fairly:  python pipeline\improve_detection.py <best.pt>   (predicts at 640; edit it for other sizes)
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, YOLO_CKPT  # noqa: E402

DATA_YAML = Path(__file__).resolve().parents[1] / "models_data" / "yolo_trainval" / "data.yaml"
RUNS = Path(__file__).resolve().parents[1] / "models_data" / "runs"
CKPTS = ROOT / "PROJECT/STEEL_CRACK_AI/checkpoints"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", default="protected", help="'protected' (copy of protected best) or e.g. yolo11s-seg.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--time-test", action="store_true", help="1 epoch on 5%% of the data, to measure speed/memory")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data", default=None, help="data.yaml to train on (default: our Train/Validation copy)")
    a = ap.parse_args()
    global DATA_YAML
    if a.data:
        DATA_YAML = Path(a.data)
    if a.name in ("protected_baseline", "experiment2"):
        sys.exit("refusing to write into an existing protected/experiment folder")

    out_dir = CKPTS / a.name
    RUNS.mkdir(parents=True, exist_ok=True)
    os.chdir(RUNS)                     # Ultralytics downloads (yolo11s-seg.pt, fonts) land on D:
    from ultralytics import YOLO

    if a.resume:
        model = YOLO(str(RUNS / a.name / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        if a.start == "protected":
            out_dir.mkdir(parents=True, exist_ok=True)
            start = out_dir / "start_copy_of_experiment1_best.pt"
            if not start.exists():
                shutil.copy2(YOLO_CKPT, start)          # COPY - the protected file is only read
            lr0 = a.lr0 or 0.0003
        else:
            start = a.start                              # pretrained COCO weights, downloaded by Ultralytics
            lr0 = a.lr0 or 0.001
        settings = dict(imgsz=a.imgsz, batch=a.batch, workers=0, optimizer="AdamW", lr0=lr0, lrf=0.05,
                        cos_lr=True, warmup_epochs=2, close_mosaic=10, patience=15, seed=0, plots=True,
                        verbose=False, flipud=0.5, degrees=10.0, amp=True)
        model = YOLO(str(start))
        t = time.time()
        if a.time_test:
            model.train(data=str(DATA_YAML), epochs=1, fraction=0.05, project=str(RUNS), name=a.name,
                        exist_ok=True, val=False, **settings)
            import torch
            secs = time.time() - t
            est = secs * 20
            info = {"name": a.name, "start": str(a.start), "imgsz": a.imgsz, "batch": a.batch,
                    "seconds_5pct": round(secs), "est_minutes_per_epoch": round(est / 60, 1),
                    "gpu_peak_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}
            print("TIMETEST", json.dumps(info))
            (RUNS / f"{a.name}_timetest.json").write_text(json.dumps(info, indent=2))
            return
        model.train(data=str(DATA_YAML), epochs=a.epochs, project=str(RUNS), name=a.name, exist_ok=True,
                    **settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    best = RUNS / a.name / "weights" / "best.pt"
    shutil.copy2(best, out_dir / f"{a.name}_best.pt")
    (out_dir / f"{a.name}_info.json").write_text(json.dumps(
        {"start": str(a.start), "imgsz": a.imgsz, "batch": a.batch, "epochs": a.epochs,
         "run_folder": str(RUNS / a.name)}, indent=2))
    print("Saved", out_dir / f"{a.name}_best.pt")


if __name__ == "__main__":
    main()
