r"""One-time helper: copy the downloaded Qwen3-VL-2B model into small 500 MB pieces (shards) on drive D:.

Why: on this laptop the Windows page file is small (C: is almost full). Opening the single 4.3 GB
weights file needs ~4.3 GB of free "commit" memory at once, which often fails with
"The paging file is too small". Small shards are opened one at a time and load reliably.
The tensors are read with normal file reads (no memory-mapping). Nothing is changed in the original.

Run:  .\.venv\Scripts\python.exe pipeline\make_qwen_shards.py
"""
import json
import shutil
import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401  (sets HF_HOME to D:)
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
DEST = common.MODELS_DIR / "Qwen3-VL-2B-Instruct-sharded"
SHARD_BYTES = 500 * 1024 * 1024
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}


def main():
    src = Path(snapshot_download(MODEL_ID))
    DEST.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():                       # config, tokenizer, processor files
        if f.suffix != ".safetensors" and not f.name.endswith(".index.json"):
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
                t = torch.frombuffer(buf, dtype=DT[meta["dtype"]]).reshape(meta["shape"]).clone()
                shard[k] = t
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
