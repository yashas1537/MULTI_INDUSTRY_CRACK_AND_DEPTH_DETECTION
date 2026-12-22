r"""Verify the protected checkpoints and create BACKUPS\STEEL_CRACK_AI_APP_BACKUP_<date>.zip.

Only ADDS a new zip to BACKUPS; never touches existing backups and refuses to overwrite an existing zip.
Contains: app\, pipeline\, small files from results\, rag_documents\, restored_from_backups\, project config,
READMEs, CLAUDE.md, start_app.bat, and checkpoints\experiment2\ (only if a new model was trained).
Excludes: DATASET, .venv, models\, models_data\, depth_pro.pt, protected .pt files, app_data\.
Run:  .\.venv\Scripts\python.exe app\app_backup.py
"""
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from part6_backup import EXPECTED, PROTECTED, sha256  # noqa: E402  (same checks as Part 6)

INCLUDE_DIRS = ["app", "pipeline", "results", "restored_from_backups", "rag_documents",
                "PROJECT/STEEL_CRACK_AI/config", "PROJECT/STEEL_CRACK_AI/checkpoints/experiment2"]
INCLUDE_FILES = ["CLAUDE.md", "README_PIPELINE.md", "README_APP.md", "start_app.bat"]
EXCLUDE_PARTS = {"__pycache__", "app_data"}
EXCLUDE_PREFIXES = ["results/yolo_eval/yolo_format_test/images",   # 530 copied dataset images
                    "results/reports/work",                          # temporary per-image files
                    "results/improve"]                                # temporary evaluation files
EXCLUDE_SUFFIXES = {".cache", ".pyc", ".npy"}
MAX_RESULT_FILE_MB = 25            # "small files" from results\


def wanted(p):
    rel = p.relative_to(ROOT).as_posix()
    if not p.is_file() or EXCLUDE_PARTS & set(p.parts) or p.suffix in EXCLUDE_SUFFIXES:
        return False
    if any(rel.startswith(x) for x in EXCLUDE_PREFIXES):
        return False
    if p.suffix == ".pt" and "checkpoints/experiment2" not in rel:
        return False
    if rel.startswith("results/") and p.stat().st_size > MAX_RESULT_FILE_MB * 1e6:
        return False
    return True


def main():
    checks = {}
    for name, exp in EXPECTED.items():
        got = sha256(PROTECTED / name)
        checks[name] = {"sha256": got, "matches_CLAUDE_md": got == exp}
        print(f"{name}: {'MATCH' if got == exp else 'MISMATCH!'} {got}")
    if not all(c["matches_CLAUDE_md"] for c in checks.values()):
        sys.exit("Protected checkpoint changed - backup stopped.")

    zpath = ROOT / "BACKUPS" / f"STEEL_CRACK_AI_APP_BACKUP_{date.today():%Y-%m-%d}.zip"
    if zpath.exists():
        sys.exit(f"{zpath.name} already exists - not overwriting.")

    files = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).exists()]
    for d in INCLUDE_DIRS:
        if (ROOT / d).exists():
            files += [p for p in sorted((ROOT / d).rglob("*")) if wanted(p)]

    manifest = {"created": date.today().isoformat(), "protected_checkpoints": checks,
                "excluded": ["DATASET", ".venv", "models\\ (Qwen, e5, Depth Pro)", "models_data\\ (datasets, runs)",
                             "BACKUPS\\depth_pro.pt", "protected .pt files",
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
