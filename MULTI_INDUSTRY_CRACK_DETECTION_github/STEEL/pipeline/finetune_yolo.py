r"""OPTIONAL fine-tuning of YOLO11n-seg, starting from a COPY of the protected checkpoint.

The protected files in checkpoints\protected_baseline are only READ (copied), never changed.
    copy  -> PROJECT\STEEL_CRACK_AI\checkpoints\experiment2\start_copy_of_experiment1_best.pt
    train -> models_data\runs\experiment2\   (training logs; C: is almost full)
    best  -> PROJECT\STEEL_CRACK_AI\checkpoints\experiment2\experiment2_best.pt
Small batch (8) and workers=0 for this laptop (4 GB GPU, little RAM).

Run:
    .\.venv\Scripts\python.exe pipeline\finetune_yolo.py --time-test     (about 5 min: measures speed only)
    .\.venv\Scripts\python.exe pipeline\finetune_yolo.py --epochs 20     (real training)
First run pipeline\make_yolo_trainset.py (makes the YOLO-format copy of Train/Validation on D:).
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
EXP2 = ROOT / "PROJECT/STEEL_CRACK_AI/checkpoints/experiment2"
SETTINGS = dict(imgsz=640, batch=8, workers=0, optimizer="AdamW", lr0=0.0002, lrf=0.1, cos_lr=True,
                warmup_epochs=1, close_mosaic=5, patience=8, seed=0, plots=True, verbose=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-test", action="store_true", help="train 1 epoch on 10%% of the data to measure speed")
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()

    EXP2.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    start = EXP2 / "start_copy_of_experiment1_best.pt"
    if not start.exists():
        shutil.copy2(YOLO_CKPT, start)          # COPY - the protected file is only read
    os.chdir(RUNS)                               # any helper downloads by Ultralytics land on D:, not in the project

    from ultralytics import YOLO
    model = YOLO(str(start))
    t = time.time()
    if a.time_test:
        model.train(data=str(DATA_YAML), epochs=1, fraction=0.1, project=str(RUNS), name="experiment2_timetest",
                    exist_ok=True, **SETTINGS)
        secs = time.time() - t
        # 10% of the training images + one full validation pass were done in `secs`
        est_epoch = secs * 10 * 0.9          # validation is a fixed cost; rough upper estimate
        out = {"time_test_seconds": round(secs), "estimated_seconds_per_epoch": round(est_epoch),
               "estimate_hours_20_epochs": round(est_epoch * 20 / 3600, 2)}
        print(json.dumps(out, indent=2))
        (RUNS / "experiment2_time_estimate.json").write_text(json.dumps(out, indent=2))
        return

    model.train(data=str(DATA_YAML), epochs=a.epochs, project=str(RUNS), name="experiment2", exist_ok=True,
                **SETTINGS)
    best = RUNS / "experiment2" / "weights" / "best.pt"
    shutil.copy2(best, EXP2 / "experiment2_best.pt")
    (EXP2 / "experiment2_info.json").write_text(json.dumps(
        {"started_from": "copy of protected experiment1_best_protected.pt", "epochs": a.epochs,
         "settings": SETTINGS, "training_minutes": round((time.time() - t) / 60, 1),
         "run_folder": str(RUNS / "experiment2")}, indent=2))
    print("Saved", EXP2 / "experiment2_best.pt")


if __name__ == "__main__":
    main()
