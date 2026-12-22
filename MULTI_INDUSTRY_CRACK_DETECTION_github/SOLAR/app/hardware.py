"""Looks at the laptop and decides which parts of the analysis can run on it.

Works on ANY Windows laptop: with or without an NVIDIA graphics card, with little or much memory.
Does not import PyTorch (the web app process stays small); the worker double-checks CUDA itself.

Parts and what they need:
  YOLO crack detection + severity + crack table + document search (RAG): any laptop (GPU or CPU)
  Qwen3-VL written texts: NVIDIA GPU with >= 2.5 GB (4-bit model, ~1.8 GB on the GPU)
  Depth Pro (camera distance, mm estimates): NVIDIA GPU with >= 3.5 GB, and >= 12 GB RAM
      or, optionally, on the processor (CPU) if "depth_on_cpu" is true in config.json and RAM >= 16 GB
      (slow: about 1-3 minutes per photo)

config.json "analysis_mode": "auto" (default) | "quick" (YOLO + RAG only, even with a GPU) | "full"
"""
import shutil
import subprocess

QWEN_MIN_VRAM_GB = 2.5
DEPTH_MIN_VRAM_GB = 3.5
DEPTH_GPU_MIN_RAM_GB = 12
DEPTH_CPU_MIN_RAM_GB = 16

_cache = {}


def detect():
    """{'gpu_name', 'vram_gb', 'ram_gb', 'cpu_threads'} - gpu_name None when there is no NVIDIA GPU."""
    if "hw" in _cache:
        return _cache["hw"]
    hw = {"gpu_name": None, "vram_gb": 0.0, "ram_gb": 0.0, "cpu_threads": 1}
    try:
        import psutil
        hw["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        hw["cpu_threads"] = psutil.cpu_count() or 1
    except Exception:  # noqa: BLE001
        pass
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
            best = max((l.rsplit(",", 1) for l in out.splitlines() if "," in l),
                       key=lambda p: float(p[1]), default=None)
            if best:
                hw["gpu_name"], hw["vram_gb"] = best[0].strip(), round(float(best[1]) / 1024, 1)
        except Exception:  # noqa: BLE001
            pass
    _cache["hw"] = hw
    return hw


def plan(config, cuda_ok=None, hw=None):
    """Decide what runs. cuda_ok: pass torch.cuda.is_available() from the worker (None = trust nvidia-smi)."""
    hw = hw or detect()
    mode = str(config.get("analysis_mode", "auto")).lower()
    gpu = hw["gpu_name"] is not None and (cuda_ok is None or cuda_ok)
    vram, ram = hw["vram_gb"], hw["ram_gb"]
    p = {"hardware": hw, "setting": mode, "device": "GPU" if gpu else "CPU",
         "qwen": gpu and vram >= QWEN_MIN_VRAM_GB, "depth": "off"}
    if gpu and vram >= DEPTH_MIN_VRAM_GB and (ram == 0 or ram >= DEPTH_GPU_MIN_RAM_GB):
        p["depth"] = "gpu"
    elif config.get("depth_on_cpu") and ram >= DEPTH_CPU_MIN_RAM_GB:
        p["depth"] = "cpu"
    if mode == "quick":
        p["qwen"], p["depth"] = False, "off"
    elif mode == "full":                 # user insists: try everything (may be slow or fail on weak laptops)
        p["qwen"] = gpu
        p["depth"] = "gpu" if gpu else "cpu"
    if p["qwen"] and p["depth"] != "off":
        p["name"] = "Full"
    elif p["qwen"] or p["depth"] != "off":
        p["name"] = "Standard"
    else:
        p["name"] = "Quick"
    p["summary"] = summary(p)
    return p


def summary(p):
    hw = p["hardware"]
    gpu = f"{hw['gpu_name']} ({hw['vram_gb']} GB)" if hw["gpu_name"] else "no NVIDIA graphics card"
    if hw["gpu_name"] and p["device"] == "CPU":
        gpu += " – not usable by the AI software (run setup_new_laptop.bat again to install the GPU version)"
    parts = ["crack detection (YOLO)", "severity", "document search"]
    if p["depth"] != "off":
        parts.append("Depth Pro distance + mm estimates" + (" (slow, on the processor)" if p["depth"] == "cpu" else ""))
    if p["qwen"]:
        parts.append("AI-written texts (Qwen)")
    skipped = []
    if p["depth"] == "off":
        skipped.append("Depth Pro / mm estimates")
    if not p["qwen"]:
        skipped.append("AI-written texts (simple texts made from the measurements are used instead)")
    s = (f"{p['name']} mode — this laptop: {gpu}, {hw['ram_gb']} GB memory. "
         f"Runs: {', '.join(parts)}.")
    if skipped:
        s += f" Skipped on this laptop: {'; '.join(skipped)}."
    return s


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    cfg = json.loads((Path(__file__).resolve().parent / "config.json").read_text(encoding="utf-8"))
    pl = plan(cfg)
    print(pl["summary"])
    if "--json" in sys.argv:
        print(json.dumps(pl, indent=2))
