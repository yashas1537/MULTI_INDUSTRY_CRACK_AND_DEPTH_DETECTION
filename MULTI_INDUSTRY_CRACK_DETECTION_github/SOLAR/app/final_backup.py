r"""Final backup zip of THIS project (STEEL, CONCRETE or SOLAR) -> STEEL\BACKUPS\<PROJECT>_FULL_BACKUP_<date>.zip

Only ADDS a new zip; never changes or deletes anything in BACKUPS and refuses to overwrite an existing zip.
Includes: project notes/READMEs/RESOURCES.md, app\ (code, configs + config backups, rules), pipeline\, docs\, PROJECT\
(ALL trained checkpoints .pt, Depth Pro source, configs), rag_documents\, results\, restored_from_backups\,
original_zip_files\, runs\, app_data\reports + database, models_data\ small files (*.json, *.yaml) and training logs
(models_data\runs without the weights copies), and the shared top-level files (README.md, RESOURCES.md, USER_GUIDE.*,
start_app.bat, launcher.py) under _top_level\.
Leaves out (listed in BACKUP_MANIFEST.json): .venv, BACKUPS, DATASET, models\, raw dataset downloads, converted
training sets, run weight copies, pretrained start weights, app_data\tmp + edge_profile, __pycache__.

Run:  .\.venv\Scripts\python.exe app\final_backup.py
"""
import hashlib
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = ROOT.parent
NAME = ROOT.name                                   # STEEL, CONCRETE or SOLAR
BACKUPS = TOP / "STEEL" / "BACKUPS"
PROTECTED = {"experiment1_best_protected.pt": "D364B99E80B7EF0ADF7E0EDE3618F732EB6DC88BC0DEEE9DE63023268738E206",
             "experiment1_last_protected.pt": "E4BA6EB683E32314BDE9F7DAC0517D6080BEB923C7D542F8F61E1D757CD2A1EA"}
INCLUDE_DIRS = ["app", "pipeline", "docs", "PROJECT", "rag_documents", "results", "restored_from_backups",
                "original_zip_files", "runs", "app_data/reports", "models_data/runs"]
TOP_FILES = ["README.md", "RESOURCES.md", "USER_GUIDE.md", "USER_GUIDE.docx", "USER_GUIDE.pdf", "start_app.bat", "launcher.py",
             "PROJECT_SUMMARY.md", "PROJECT_SUMMARY.docx", "PROJECT_SUMMARY.pdf"]
EXCLUDED = [".venv (Python environment - rebuilt by setup_new_laptop.bat)",
            "BACKUPS (older backups, Depth Pro copy - never changed)",
            "DATASET (steel Steelcrack images - already in BACKUPS\\STEEL_CRACK_AI_DATASET_BACKUP.zip)",
            "models\\ (Qwen3-VL-2B 4.3 GB, e5-small-v2, depth_pro.pt - downloadable; depth_pro.pt also in BACKUPS)",
            "models_data\\datasets (raw dataset downloads and extracts - see RESOURCES.md for links + checksums)",
            "models_data converted training/test sets, e.g. models_data\\yolo_solar (rebuilt by the pipeline\\make_*.py scripts)",
            "the user's own solar zip (models_data\\datasets\\user_solar_download - SHA-256 in RESOURCES.md)",
            "models_data\\runs\\*\\weights (copies of the checkpoints that ARE included)",
            "models_data\\pretrained (yolo11s-seg.pt download / experiment6 copy)",
            "app_data\\tmp, app_data\\edge_profile (temporary files)", "__pycache__, *.pyc, *.cache"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


def wanted(p):
    parts = set(p.parts)
    if not p.is_file() or "__pycache__" in parts or p.suffix in {".pyc", ".cache"}:
        return False
    rel = p.relative_to(ROOT).as_posix()
    if rel.startswith("models_data/runs/") and "/weights/" in rel:
        return False
    return True


def main():
    checks = {}
    prot_dir = TOP / "STEEL/PROJECT/STEEL_CRACK_AI/checkpoints/protected_baseline"
    for n, exp in PROTECTED.items():
        got = sha256(prot_dir / n)
        checks[n] = {"sha256": got, "matches_record": got == exp}
        print(f"{n}: {'MATCH' if got == exp else 'MISMATCH!'}")
    if not all(c["matches_record"] for c in checks.values()):
        sys.exit("Protected checkpoint changed - backup stopped.")
    label = (sys.argv[1].upper() + "_") if len(sys.argv) > 1 else ""      # e.g. FINAL -> SOLAR_FULL_BACKUP_FINAL_<date>
    zpath = BACKUPS / f"{NAME}_FULL_BACKUP_{label}{date.today():%Y-%m-%d}.zip"
    if zpath.exists():
        sys.exit(f"{zpath.name} already exists - not overwriting.")
    files = [(p, p.relative_to(ROOT).as_posix()) for p in sorted(ROOT.iterdir()) if p.is_file()]
    for d in INCLUDE_DIRS:
        if (ROOT / d).exists():
            files += [(p, p.relative_to(ROOT).as_posix()) for p in sorted((ROOT / d).rglob("*")) if wanted(p)]
    md = ROOT / "models_data"
    files += [(p, p.relative_to(ROOT).as_posix()) for p in sorted(md.glob("*")) if p.is_file()]
    db = ROOT / "app_data"
    files += [(p, p.relative_to(ROOT).as_posix()) for p in sorted(db.glob("*.db"))]
    files += [(TOP / f, f"_top_level/{f}") for f in TOP_FILES if (TOP / f).exists()]
    manifest = {"created": date.today().isoformat(), "project": NAME, "protected_checkpoints": checks,
                "excluded": EXCLUDED, "checkpoints_sha256": {}, "files": {}}
    for p, rel in files:
        if p.suffix == ".pt":
            manifest["checkpoints_sha256"][rel] = sha256(p)
    BACKUPS.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, rel in files:
            z.write(p, rel)
            manifest["files"][rel] = p.stat().st_size
        z.writestr("BACKUP_MANIFEST.json", json.dumps(manifest, indent=1))
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        n = len(z.namelist())
    print(f"Created {zpath}\n  {n} files, {zpath.stat().st_size / 1e6:.1f} MB, integrity test: {'OK' if bad is None else 'FAILED at ' + bad}")
    print(f"  SHA-256: {sha256(zpath)}")
    print(f"  checkpoints inside: {len(manifest['checkpoints_sha256'])}")


if __name__ == "__main__":
    main()
