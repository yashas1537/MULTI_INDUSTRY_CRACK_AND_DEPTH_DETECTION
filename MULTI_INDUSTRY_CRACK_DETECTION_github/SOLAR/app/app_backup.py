r"""Create SOLAR\BACKUPS\SOLAR_CRACK_AI_APP_BACKUP_<date>.zip (code + small results + trained solar models). (The main backup is app\final_backup.py -> STEEL\BACKUPS.)

Only ADDS a new zip; refuses to overwrite an existing zip.
Contains: app\, pipeline\, small files from results\, rag_documents\, docs\, original_zip_files\ (marked NOT USED),
README / CLAUDE.md, start_app.bat, and the trained solar checkpoints (*_best.pt + *_info.json, with SHA-256).
Excludes: .venv, models\ (Qwen, e5, Depth Pro), models_data\ (datasets, training runs), app_data\ (reports, DB).
Run:  .\.venv\Scripts\python.exe app\app_backup.py
"""
import hashlib
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPTS = ROOT / "PROJECT/SOLAR_CRACK_AI/checkpoints"
INCLUDE_DIRS = ["app", "pipeline", "results", "rag_documents", "docs", "original_zip_files"]
INCLUDE_FILES = ["CLAUDE.md", "README.md", "README_APP.md", "README_NEW_LAPTOP.md", "start_app.bat",
                 "requirements_app.txt", "setup_new_laptop.bat", "setup_new_laptop.ps1"]
EXCLUDE_PARTS = {"__pycache__", "app_data"}
EXCLUDE_PREFIXES = ["results/reports/work", "results/rag/index"]   # index is rebuilt by rag_module.build_index
EXCLUDE_SUFFIXES = {".cache", ".pyc", ".npy"}
MAX_RESULT_FILE_MB = 25


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest().upper()


def wanted(p):
    rel = p.relative_to(ROOT).as_posix()
    if not p.is_file() or EXCLUDE_PARTS & set(p.parts) or p.suffix in EXCLUDE_SUFFIXES or p.suffix == ".pt":
        return False
    if any(rel.startswith(x) for x in EXCLUDE_PREFIXES):
        return False
    if rel.startswith("results/") and p.stat().st_size > MAX_RESULT_FILE_MB * 1e6:
        return False
    return True


def main():
    zpath = ROOT / "BACKUPS" / f"SOLAR_CRACK_AI_APP_BACKUP_{date.today():%Y-%m-%d}.zip"
    if zpath.exists():
        sys.exit(f"{zpath.name} already exists - not overwriting.")
    zpath.parent.mkdir(exist_ok=True)
    models = sorted(CKPTS.rglob("*_best.pt")) + sorted(CKPTS.rglob("*_info.json"))
    sums = {p.relative_to(ROOT).as_posix(): sha256(p) for p in models if p.suffix == ".pt"}
    for k, v in sums.items():
        print(f"{k}: {v}")
    files = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).exists()] + models
    for d in INCLUDE_DIRS:
        if (ROOT / d).exists():
            files += [p for p in sorted((ROOT / d).rglob("*")) if wanted(p)]
    manifest = {"created": date.today().isoformat(), "checkpoint_sha256": sums,
                "excluded": [".venv", "models\\ (Qwen, e5, Depth Pro)", "models_data\\ (datasets, runs)",
                             "app_data\\ (reports, uploads, database)", *EXCLUDE_PREFIXES,
                             f"results files larger than {MAX_RESULT_FILE_MB} MB"],
                "files": {}}
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            z.write(p, rel)
            manifest["files"][rel] = {"bytes": p.stat().st_size}
        z.writestr("BACKUP_MANIFEST.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        n = len(z.namelist())
    print(f"Created {zpath} - {n} files, {zpath.stat().st_size/1e6:.1f} MB, integrity test: "
          f"{'OK' if bad is None else 'FAILED at ' + bad}")
    print(f"SHA-256 of zip: {sha256(zpath)}")


if __name__ == "__main__":
    main()
