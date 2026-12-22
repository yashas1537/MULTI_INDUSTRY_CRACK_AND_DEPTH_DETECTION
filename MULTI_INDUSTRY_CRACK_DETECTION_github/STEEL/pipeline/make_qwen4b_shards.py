r"""Download Qwen3-VL-4B-Instruct (free, Hugging Face) and copy it into 500 MB shards, for the 2B-vs-4B test.

Same method as make_qwen_shards.py (small shards load reliably with this laptop's small page file).
Download -> models_data\qwen4b_download\ ; shards -> models\Qwen3-VL-4B-Instruct-sharded\ .
The 2B model and the apps are NOT changed.

Run:  .\.venv\Scripts\python.exe pipeline\make_qwen4b_shards.py
"""
import json
import os
import shutil
import struct
import sys
from pathlib import Path

os.environ.pop("HF_HUB_OFFLINE", None)
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
DL = ROOT / "models_data" / "qwen4b_download"
DEST = ROOT / "models" / "Qwen3-VL-4B-Instruct-sharded"
SHARD_BYTES = 500 * 1024 * 1024
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}


def main():
    src = Path(snapshot_download(MODEL_ID, local_dir=str(DL)))
    print("downloaded:", src, flush=True)
    if (DEST / "model.safetensors.index.json").exists():
        print("shards already exist:", DEST); return
    DEST.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and not f.name.endswith(".index.json"):
            shutil.copy2(f, DEST / f.name)
    weight_map, shard, size, n = {}, {}, 0, 0

    def flush():
        nonlocal shard, size, n
        if shard:
            n += 1
            name = f"model-{n:05d}.safetensors"
            save_file(shard, str(DEST / name), metadata={"format": "pt"})
            for k in shard:
                weight_map[k] = name
            shard, size = {}, 0

    for st in sorted(src.glob("*.safetensors")):
        with open(st, "rb") as fh:
            hlen = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(hlen))
            base = 8 + hlen
            for k, meta in header.items():
                if k == "__metadata__":
                    continue
                a, b = meta["data_offsets"]
                fh.seek(base + a)
                buf = bytearray(fh.read(b - a))
                shard[k] = torch.frombuffer(buf, dtype=DT[meta["dtype"]]).reshape(meta["shape"]).clone()
                size += b - a
                if size >= SHARD_BYTES:
                    flush()
    flush()
    total = sum((DEST / v).stat().st_size for v in set(weight_map.values()))
    (DEST / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    print(f"Done: {n} shards, {total/1e9:.2f} GB -> {DEST}")


if __name__ == "__main__":
    main()
