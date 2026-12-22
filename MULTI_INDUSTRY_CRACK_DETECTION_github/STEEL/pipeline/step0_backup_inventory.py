r"""STEP 0 - Inventory of BACKUPS\*.zip and copy of useful small files.

- Only READS the zips in BACKUPS (never changes them).
- Copies useful, non-duplicate small files to restored_from_backups\<zip name>\.
- Skips: the dataset zip, model weights (.pt), the Depth Pro source (already in PROJECT),
  and files identical to ones already copied from an earlier zip.
- Writes results\backup_inventory.md.
"""
import hashlib
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKUPS = ROOT / "BACKUPS"
DEST = ROOT / "restored_from_backups"
REPORT = ROOT / "results/backup_inventory.md"
PROTECTED = ROOT / "PROJECT/STEEL_CRACK_AI/checkpoints/protected_baseline"
SKIP_ZIPS = {"STEEL_CRACK_AI_DATASET_BACKUP.zip"}
MAX_COPY = 5 * 1024 * 1024  # do not copy files bigger than 5 MB (e.g. the 54 MB notebook, already in PROJECT)


def crc_of_file(p):
    crc = 0
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            crc = zlib.crc32(block, crc)
    return crc & 0xFFFFFFFF


protected_crc = {crc_of_file(p): p.name for p in PROTECTED.glob("*.pt")}
project_files = {(p.name, p.stat().st_size) for p in (ROOT / "PROJECT").rglob("*") if p.is_file()}

seen_zip_sig = {}   # (size, crc of whole zip) -> name, to spot identical zips
seen_entries = set()
rows = []
for z in sorted(BACKUPS.glob("*.zip")):
    if z.name in SKIP_ZIPS:
        rows.append((z.name, "Dataset images/masks/edges (already restored and verified)", "-", "no (skipped)"))
        continue
    sig = (z.stat().st_size, hashlib.md5(open(z, "rb").read(4 << 20)).hexdigest())
    if sig in seen_zip_sig:
        rows.append((z.name, f"Identical copy of {seen_zip_sig[sig]}", "-", "no (duplicate)"))
        continue
    seen_zip_sig[sig] = z.name

    zf = zipfile.ZipFile(z)
    entries = [i for i in zf.infolist() if not i.is_dir()]
    copied, notes = [], []
    for e in entries:
        name = Path(e.filename).name
        if e.filename.endswith(".pt"):
            match = protected_crc.get(e.CRC)
            notes.append(f"`{e.filename}` = {'identical to ' + match if match else 'NOT identical to protected checkpoints'}")
            continue
        if "ml-depth-pro/" in e.filename:
            continue
        key = (name, e.CRC)
        if key in seen_entries:
            continue
        seen_entries.add(key)
        if e.file_size > MAX_COPY:
            if (name, e.file_size) in project_files:
                notes.append(f"`{name}` ({e.file_size/1e6:.0f} MB) not copied - same file already in PROJECT")
            continue
        out = DEST / z.stem / e.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zf.read(e))
        copied.append(e.filename)

    has_dp = any("ml-depth-pro/" in e.filename for e in entries)
    kinds = sorted({Path(e.filename).suffix.lower() or "(no ext)" for e in entries})
    desc = f"{len(entries)} files ({', '.join(kinds)})."
    if has_dp:
        desc += " Depth Pro source code (same as PROJECT copy)."
    if notes:
        desc += " " + " ".join(notes) + "."
    if copied:
        desc += f" Copied {len(copied)} new file(s): " + ", ".join(f"`{c}`" for c in copied[:12])
        if len(copied) > 12:
            desc += f" ... (+{len(copied)-12})"
    rows.append((z.name, desc, "", "yes" if copied else "no (nothing new)"))

USE = {
    "STEEL_CRACK_AI_NOTEBOOK_RECOVERY.zip": "Parts 3, 4 (Qwen prompts, RAG design + source list in notebook)",
    "STEEL_CRACK_AI_PROGRESS_BACKUP.zip": "Part 2 (earlier depth result), Part 1 (validation metrics)",
    "STEEL_CRACK_AI_PROJECT_FILES_BACKUP.zip": "Part 1 (earlier test metrics), Part 2",
    "STEEL_CRACK_AI_RECOVERY_PACKAGE (1).zip": "Parts 1-4 (superset; manifests)",
    "STEEL_CRACK_AI_TODAY_BACKUP.zip": "Records only",
    "STEEL_CRACK_AI_UPDATED_BACKUP.zip": "Part 1 (earlier YOLO inference on test 000001)",
    "STEEL_CRACK_AI_YOLO_BACKUP.zip": "Check of YOLO weights only",
}
lines = ["# Backup inventory (Step 0)", "",
         "All zips were only read; nothing in BACKUPS was changed. Copies are in `restored_from_backups\\`.", "",
         "| Zip file | What is inside | Useful for which part | Will use |", "|---|---|---|---|"]
for name, desc, use, will in rows:
    lines.append(f"| {name} | {desc} | {use or USE.get(name, '-')} | {will} |")
REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
