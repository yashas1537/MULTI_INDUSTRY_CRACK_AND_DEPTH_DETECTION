r"""PART 6 - Verify protected checkpoints and create BACKUPS\STEEL_CRACK_AI_FINAL_BACKUP_<date>.zip.

Only ADDS a new zip to BACKUPS; never touches existing backups. Refuses to overwrite an existing zip.
Run:  .\.venv\Scripts\python.exe pipeline\part6_backup.py
"""
import hashlib
import json
import sys
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {  # from CLAUDE.md section 4
    "experiment1_best_protected.pt": "D364B99E80B7EF0ADF7E0EDE3618F732EB6DC88BC0DEEE9DE63023268738E206",
    "experiment1_last_protected.pt": "E4BA6EB683E32314BDE9F7DAC0517D6080BEB923C7D542F8F61E1D757CD2A1EA",
}
PROTECTED = ROOT / "PROJECT/STEEL_CRACK_AI/checkpoints/protected_baseline"
INCLUDE_DIRS = ["pipeline", "results", "restored_from_backups", "rag_documents", "PROJECT/STEEL_CRACK_AI/config"]
INCLUDE_FILES = ["CLAUDE.md", "README_PIPELINE.md"]
EXCLUDE_PARTS = {"__pycache__"}
EXCLUDE_PREFIXES = ["results/yolo_eval/yolo_format_test/images",   # 530 copied dataset images
                    "results/reports/work"]                          # temporary per-image files
EXCLUDE_SUFFIXES = {".cache", ".pt", ".pyc"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


def main():
    checks = {}
    for name, exp in EXPECTED.items():
        got = sha256(PROTECTED / name)
        checks[name] = {"sha256": got, "matches_CLAUDE_md": got == exp}
        print(f"{name}: {'MATCH' if got == exp else 'MISMATCH!'} {got}")
    if not all(c["matches_CLAUDE_md"] for c in checks.values()):
        sys.exit("Protected checkpoint changed - backup stopped.")

    zpath = ROOT / "BACKUPS" / f"STEEL_CRACK_AI_FINAL_BACKUP_{date.today():%Y-%m-%d}.zip"
    if zpath.exists():
        sys.exit(f"{zpath.name} already exists - not overwriting.")

    files = [ROOT / f for f in INCLUDE_FILES]
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            rel = p.relative_to(ROOT).as_posix()
            if (p.is_file() and not EXCLUDE_PARTS & set(p.parts) and p.suffix not in EXCLUDE_SUFFIXES
                    and not any(rel.startswith(x) for x in EXCLUDE_PREFIXES)):
                files.append(p)

    manifest = {"created": date.today().isoformat(), "protected_checkpoints": checks,
                "excluded": ["DATASET", ".venv", "model downloads (models_data)", "BACKUPS\\depth_pro.pt",
                             "protected .pt files", *EXCLUDE_PREFIXES],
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
    print(f"Created {zpath} - {n} files, {zpath.stat().st_size/1e6:.1f} MB, integrity test: {'OK' if bad is None else 'FAILED at ' + bad}")
    print(f"SHA-256 of zip: {sha256(zpath)}")


if __name__ == "__main__":
    main()
