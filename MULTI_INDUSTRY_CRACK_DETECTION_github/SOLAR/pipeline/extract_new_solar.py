r"""Safely extract the chosen new Roboflow solar zips (all CC BY 4.0, checked in README.dataset.txt) to
models_data\datasets\<short>_extract\ . Zips are only read (never changed). Run with -I (untrusted data).

Used (one version per Roboflow project):
  dfs      Detection for defects in solar panels v10 (defects-kgig6)       - v7, v9, yolo11.zip(=v9) not used
  pvfaults pv_faults_yolo v1 (superfly)
  cracks   Solar Panel Cracks v1 (ali-rwfnz)
  damage   Solar Panel Damage Detection v4 (solar-panel-damage-classification-crto7) - v3 (same pictures) not used
  fault    Solar Panel Fault Dataset v1 (yolo-fisdp)
  birddrop Bird Drop Detection v1 (research-smnje)
Not used: Solar Panel Dataset - 6rainstorm (identical file to the user's own zip, already in solar1).
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "models_data/datasets/roboflow_new_download"
DS = ROOT / "models_data/datasets"
CHOSEN = {
    "dfs": "Detection for defects in solar panels.v10i.yolov11.zip",
    "pvfaults": "pv_faults_yolo.v1i.yolov11.zip",
    "cracks": "Solar Panel Cracks.v1i.yolov11.zip",
    "damage": "Solar Panel Damage Detection.v4i.yolov11.zip",
    "fault": "Solar Panel Fault Dataset.v1i.yolov11.zip",
    "birddrop": "Bird Drop Detection.v1i.yolov11.zip",
}
OK_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".txt", ".yaml"}


def main():
    for short, name in CHOSEN.items():
        out = (DS / f"{short}_extract").resolve()
        if out.exists() and any(out.iterdir()):
            print(f"{short}: already extracted -> skip")
            continue
        out.mkdir(parents=True, exist_ok=True)
        n = skipped = 0
        with zipfile.ZipFile(DL / name) as zf:
            for m in zf.infolist():
                if m.is_dir():
                    continue
                dst = (out / m.filename).resolve()
                if out not in dst.parents or Path(m.filename).suffix.lower() not in OK_EXT:
                    skipped += 1
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(m))
                n += 1
        print(f"{short}: {n} files extracted, {skipped} skipped (unsafe path / other type)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
