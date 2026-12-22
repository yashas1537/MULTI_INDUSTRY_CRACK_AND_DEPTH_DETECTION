r"""Train a CONCRETE crack segmentation model (YOLO11-seg) - same careful method as the steel experiments 3-6.

Start weights (all inside this project):
  models_data\pretrained\yolo11s-seg.pt                 COCO-pretrained YOLO11s-seg (Ultralytics, free)
  models_data\pretrained\steel_experiment6_best.pt      COPY of the steel app model (already knows "crack")
Training logs -> models_data\runs\<name>\ ; best model copied to PROJECT\CONCRETE_CRACK_AI\checkpoints\<name>\

Examples:
  python pipeline\train_yolo_v3.py --name t_coco800 --start models_data\pretrained\yolo11s-seg.pt --imgsz 800 --batch 6 --time-test
  python pipeline\train_yolo_v3.py --name concrete1 --start models_data\pretrained\steel_experiment6_best.pt --imgsz 800 --batch 6 --epochs 40
Then measure fairly (settings chosen on Validation, measured on Test):  python pipeline\eval_concrete.py <best.pt> ...
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "models_data" / "yolo_concrete" / "data.yaml"
RUNS = ROOT / "models_data" / "runs"
CKPTS = ROOT / "PROJECT/CONCRETE_CRACK_AI/checkpoints"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", required=True, help="start weights (.pt), path relative to the project folder or absolute")
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--time-test", action="store_true", help="1 epoch on 5%% of the data, to measure speed/memory")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data", default=None, help="data.yaml (default: models_data\\yolo_concrete\\data.yaml)")
    a = ap.parse_args()
    data = Path(a.data) if a.data else DATA_YAML
    start = Path(a.start) if Path(a.start).is_absolute() else ROOT / a.start

    out_dir = CKPTS / a.name
    RUNS.mkdir(parents=True, exist_ok=True)
    os.chdir(RUNS)
    from ultralytics import YOLO

    if a.resume:
        YOLO(str(RUNS / a.name / "weights" / "last.pt")).train(resume=True)
    else:
        lr0 = a.lr0 or (0.001 if "yolo11" in start.name else 0.0005)
        settings = dict(imgsz=a.imgsz, batch=a.batch, workers=0, optimizer="AdamW", lr0=lr0, lrf=0.05,
                        cos_lr=True, warmup_epochs=2, close_mosaic=10, patience=15, seed=0, plots=True,
                        verbose=False, flipud=0.5, degrees=10.0, amp=True)
        model = YOLO(str(start))
        t = time.time()
        if a.time_test:
            model.train(data=str(data), epochs=1, fraction=0.05, project=str(RUNS), name=a.name,
                        exist_ok=True, val=False, **settings)
            import torch
            secs = time.time() - t
            info = {"name": a.name, "start": str(start.name), "imgsz": a.imgsz, "batch": a.batch,
                    "seconds_5pct": round(secs), "est_minutes_per_epoch": round(secs * 20 / 60, 1),
                    "gpu_peak_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}
            print("TIMETEST", json.dumps(info))
            (RUNS / f"{a.name}_timetest.json").write_text(json.dumps(info, indent=2))
            return
        model.train(data=str(data), epochs=a.epochs, project=str(RUNS), name=a.name, exist_ok=True, **settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RUNS / a.name / "weights" / "best.pt", out_dir / f"{a.name}_best.pt")
    (out_dir / f"{a.name}_info.json").write_text(json.dumps(
        {"start": str(start.name), "imgsz": a.imgsz, "batch": a.batch, "epochs": a.epochs,
         "data": (str(data.relative_to(ROOT).parent).replace("\\", "/") if data.is_relative_to(ROOT) else str(data))
                 + (" (CrackSeg9k CC0 + Ozgenel CC BY 4.0)" if "combined" in str(data)
                    else " (CrackSeg9k concrete walls, CC0)"),
         "lr0": lr0 if not a.resume else None,
         "run_folder": f"models_data/runs/{a.name}"}, indent=2))
    print("Saved", out_dir / f"{a.name}_best.pt")


if __name__ == "__main__":
    main()
