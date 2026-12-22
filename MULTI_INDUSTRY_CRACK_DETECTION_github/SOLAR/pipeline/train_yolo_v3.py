r"""Train a SOLAR model (YOLO11 DETECTION, 6 classes; or segmentation if the start weights are -seg).

Start weights (inside this project):
  models_data\pretrained\yolo11s.pt     COCO-pretrained YOLO11s detection (Ultralytics, AGPL-3.0, free)
Training logs -> models_data\runs\<name>\ ; best model copied to PROJECT\SOLAR_CRACK_AI\checkpoints\<name>\

Examples:
  python pipeline\train_yolo_v3.py --name t_solar --start models_data\pretrained\yolo11s.pt --imgsz 640 --batch 12 --time-test
  python pipeline\train_yolo_v3.py --name solar1 --start models_data\pretrained\yolo11s.pt --imgsz 640 --batch 12 --epochs 80
Then measure on Test:  python pipeline\eval_solar.py <best.pt>
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "models_data" / "yolo_solar" / "data.yaml"
RUNS = ROOT / "models_data" / "runs"
CKPTS = ROOT / "PROJECT/SOLAR_CRACK_AI/checkpoints"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", required=True, help="start weights (.pt), path relative to the project folder or absolute")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--close-mosaic", type=int, default=10, help="last N epochs without mosaic")
    ap.add_argument("--time-test", action="store_true", help="1 epoch on 20%% of the data, to measure speed/memory")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data", default=None, help="data.yaml (default: models_data\\yolo_solar\\data.yaml)")
    a = ap.parse_args()
    data = Path(a.data) if a.data else DATA_YAML
    start = Path(a.start) if Path(a.start).is_absolute() else ROOT / a.start

    out_dir = CKPTS / a.name
    RUNS.mkdir(parents=True, exist_ok=True)
    os.chdir(RUNS)
    from ultralytics import YOLO

    lr0 = a.lr0 or 0.001
    if a.resume:
        YOLO(str(RUNS / a.name / "weights" / "last.pt")).train(resume=True)
    else:
        # flipud: panels look the same upside down; small rotation for tilted photos; colours kept mostly natural
        settings = dict(imgsz=a.imgsz, batch=a.batch, workers=0, optimizer="AdamW", lr0=lr0, lrf=0.05,
                        cos_lr=True, warmup_epochs=3, close_mosaic=a.close_mosaic, patience=a.patience, seed=0, plots=True,
                        verbose=False, flipud=0.5, degrees=10.0, amp=True)
        model = YOLO(str(start))
        t = time.time()
        if a.time_test:
            model.train(data=str(data), epochs=1, fraction=0.2, project=str(RUNS), name=a.name,
                        exist_ok=True, val=False, **settings)
            import torch
            secs = time.time() - t
            info = {"name": a.name, "start": str(start.name), "imgsz": a.imgsz, "batch": a.batch,
                    "seconds_20pct": round(secs), "est_minutes_per_epoch": round(secs * 5 / 60, 1),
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
                 + (" (user's Roboflow solar set, CC BY 4.0, re-split by near-duplicate groups)" if data == DATA_YAML
                    else " (see that folder's data.yaml and results\\solar2_data\\dataset_report.json)"),
         "lr0": lr0, "run_folder": f"models_data/runs/{a.name}"}, indent=2))
    print("Saved", out_dir / f"{a.name}_best.pt")


if __name__ == "__main__":
    main()
