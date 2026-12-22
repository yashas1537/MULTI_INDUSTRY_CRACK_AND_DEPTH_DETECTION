"""Shared helpers for the SOLAR_CRACK_AI pipeline (YOLO, Depth Pro, GPU memory)."""
import gc
import os
import sys
from pathlib import Path

# All models live INSIDE this project folder (relative paths -> the folder can be moved/copied as one):
#   models\hf_cache\ (e5-small-v2), models\Qwen3-VL-2B-Instruct-sharded\, models\depth_pro.pt
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODELS_DATA = Path(__file__).resolve().parents[1] / "models_data"   # datasets, tiles, training runs
_MODEL_CACHE = Path(os.environ.get("SOLAR_MODEL_CACHE", str(MODELS_DIR / "hf_cache")))
_MODEL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_MODEL_CACHE))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if (_MODEL_CACHE / "hub").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")   # all models are already in SOLAR\models -> never go online
os.environ.setdefault("USE_HUB_KERNELS", "NO")   # hub kernels need triton, which does not exist on Windows

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
YOLO_CKPT = None   # the solar model is set in app\config.json ("yolo_checkpoint") and passed to load_yolo()
DEPTH_PRO_SRC = ROOT / "PROJECT/SOLAR_CRACK_AI/models/depth/ml-depth-pro/src"
# models\depth_pro.pt = exact copy of BACKUPS\depth_pro.pt (SHA-256 3EB35CA6...C0CE). BACKUPS copy is the fallback.
DEPTH_PRO_CKPT = MODELS_DIR / "depth_pro.pt"
if not DEPTH_PRO_CKPT.exists():
    DEPTH_PRO_CKPT = ROOT / "BACKUPS/depth_pro.pt"   # loaded in place - never changed
YOLO_CONF = 0.25                                   # project default (validated_project_configuration.json)
RING_PX = 31                                       # surrounding-surface ring size, same as earlier notebook (cell 203)

DEPTH_NOTE = ("Depth Pro estimates the distance from the camera to the visible surface (in metres) and, from that, "
              "the rough tilt of the panel. It does NOT measure the depth of a crack in the glass or cell, and it "
              "cannot see dirt, snow or hot spots. Cell cracks need electroluminescence (EL) imaging; hot spots need "
              "a thermal (infrared) camera.")


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ----------------------------------------------------------------------------- YOLO
def app_yolo_checkpoint():
    """The solar model chosen in app\\config.json ("yolo_checkpoint", relative to the project folder)."""
    import json
    cfg = json.loads((ROOT / "app/config.json").read_text(encoding="utf-8"))
    p = Path(cfg["yolo_checkpoint"])
    return p if p.is_absolute() else ROOT / p


def load_yolo(ckpt=YOLO_CKPT):
    """Load a YOLO model once (read-only use of the checkpoint) - for many images/frames.
    No checkpoint given -> the model set in app\\config.json."""
    from ultralytics import YOLO
    if ckpt is None:
        ckpt = app_yolo_checkpoint()
    model = YOLO(str(ckpt))
    # predict at the image size the model was trained at (640 for the older models, 800 for experiment4)
    try:
        model.crack_imgsz = int((model.ckpt or {}).get("train_args", {}).get("imgsz", 640))
    except Exception:  # noqa: BLE001
        model.crack_imgsz = 640
    return model


def yolo_on_image(model, img_bgr, conf=YOLO_CONF, source=""):
    """Run an already-loaded YOLO model on a BGR image array. Returns (union mask, info dict)."""
    h, w = img_bgr.shape[:2]
    res = model.predict(img_bgr, imgsz=getattr(model, "crack_imgsz", 640), conf=conf, verbose=False, retina_masks=True)[0]
    mask = np.zeros((h, w), bool)
    cracks = []
    if res.masks is not None:
        for m, box, c in zip(res.masks.data.cpu().numpy(), res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            m = m > 0.5
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            mask |= m
            cracks.append(describe_crack(m, box, float(c), w, h))
    info = {"image": str(source), "width": w, "height": h, "confidence_threshold": conf,
            "crack_count": len(cracks), "crack_pixels": int(mask.sum()),
            "crack_area_percent": round(100 * mask.sum() / (h * w), 3), "cracks": cracks}
    return mask, info


def run_yolo(image_path, conf=YOLO_CONF):
    """Run the solar YOLO model (app\\config.json) on one image file. Returns (union mask bool HxW, info dict). Frees GPU after."""
    model = load_yolo()
    mask, info = yolo_on_image(model, cv2.imread(str(image_path)), conf, source=image_path)
    del model
    free_gpu()
    return mask, info


def _region(cx, cy, w, h):
    v = "top" if cy < h / 3 else "bottom" if cy > 2 * h / 3 else "middle"
    hz = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "centre"
    return "centre" if (v, hz) == ("middle", "centre") else f"{v}-{hz}"


def describe_crack(m, box, conf, w, h):
    ys, xs = np.nonzero(m)
    x1, y1, x2, y2 = [float(v) for v in box]
    length = 0.0
    orient = "unknown"
    if len(xs) >= 5:
        # length ~ longest side of the minimum-area rotated rectangle around the crack pixels
        (cx_, cy_), (rw, rh), ang = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        length = float(max(rw, rh))
        # orientation from principal axis of the pixels
        cov = np.cov(np.vstack([xs - xs.mean(), ys - ys.mean()]))
        vx, vy = np.linalg.eigh(cov)[1][:, -1]
        a = abs(np.degrees(np.arctan2(vy, vx))) % 180
        a = min(a, 180 - a)
        orient = "horizontal" if a < 25 else "vertical" if a > 65 else "diagonal"
    area = int(m.sum())
    return {"confidence": round(conf, 3), "bbox_xyxy": [round(v) for v in (x1, y1, x2, y2)],
            "location": _region((x1 + x2) / 2, (y1 + y2) / 2, w, h), "orientation": orient,
            "area_px": area, "approx_length_px": round(length, 1),
            "approx_mean_width_px": round(area / length, 1) if length > 0 else None}


def overlay_image(img_bgr, mask, color=(0, 0, 255)):
    o = img_bgr.copy()
    o[mask] = (0.45 * o[mask] + 0.55 * np.array(color)).astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(o, cnts, -1, color, 1)
    return o


# ----------------------------------------------------------------------------- Depth Pro
def run_depth_pro(image_path):
    """Run Apple Depth Pro (half precision on GPU if possible, else CPU). Returns (depth HxW metres, info)."""
    return run_depth_pro_many([image_path])[0]


def _build_depth_pro(dev, prec):
    """Build Depth Pro with low RAM use.
    The model skeleton is made on the 'meta' device (no memory), then the fp16 weights from
    BACKUPS\\depth_pro.pt are attached directly (assign=True). Process memory peak ~3.7 GB instead of ~7.6 GB
    (the original code first builds a full fp32 model, then loads the weights on top)."""
    import depth_pro
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
    from dataclasses import replace
    from torchvision.transforms import Compose, ToTensor, Normalize, ConvertImageDtype

    transform = Compose([ToTensor(), Normalize([0.5] * 3, [0.5] * 3), ConvertImageDtype(prec)])
    try:
        with torch.device("meta"):
            model, _ = depth_pro.create_model_and_transforms(
                config=replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None),
                device=torch.device("meta"), precision=prec)
        # weights go straight to the target device (GPU): no extra 2 GB copy in RAM
        state = torch.load(str(DEPTH_PRO_CKPT), map_location=dev, weights_only=True)
        state = {k: (v.to(prec) if v.is_floating_point() and v.dtype != prec else v) for k, v in state.items()}
        model.load_state_dict(state, strict=True, assign=True)
        del state
        left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
        if left:
            raise RuntimeError(f"meta tensors left: {left[:3]}")
    except torch.cuda.OutOfMemoryError:
        model = state = None
        raise                      # caller switches to CPU
    except Exception:  # fall back to the original (memory-hungry) way
        model = state = None
        gc.collect()
        model, _ = depth_pro.create_model_and_transforms(
            config=replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(DEPTH_PRO_CKPT)),
            device=torch.device("cpu"), precision=prec)
    _chunk_patch_encoder(model.encoder, DEPTH_PATCH_CHUNK)
    if dev.type == "cuda":
        # give spare GPU memory back between the big steps. On Windows every GPU allocation is also charged
        # to system memory, so this lowers the peak by ~0.8 GB (5.0 -> 4.3 GB reserved)
        for mod in (model.encoder, model.decoder, model.head):
            mod.register_forward_hook(lambda *_: torch.cuda.empty_cache())
    return model.to(dev).eval(), transform


DEPTH_PATCH_CHUNK = 7   # Depth Pro tiles per GPU pass (original: all 35 at once -> ~3.7 GB GPU, spills into RAM)


def _chunk_patch_encoder(enc, chunk):
    """Run Depth Pro's patch encoder on its 35 image tiles in small groups instead of all at once.
    Same maths, same result; much lower GPU memory, so the 4 GB card no longer spills into system RAM.
    The encoder's two feature hooks are re-joined after the groups."""
    pe = enc.patch_encoder
    orig = pe.forward

    def forward(x, *a, **k):
        if x.shape[0] <= chunk:
            return orig(x, *a, **k)
        outs, h0, h1 = [], [], []
        for part in torch.split(x, chunk, dim=0):
            outs.append(orig(part, *a, **k))
            h0.append(enc.backbone_highres_hook0)
            h1.append(enc.backbone_highres_hook1)
        enc.backbone_highres_hook0 = torch.cat(h0, 0)
        enc.backbone_highres_hook1 = torch.cat(h1, 0)
        return torch.cat(outs, 0)

    pe.forward = forward


def run_depth_pro_many(image_paths, progress=None):
    """Run Depth Pro on several images, loading the model ONCE. Returns list of (depth, info).
    Half precision on GPU; if the GPU runs out of memory, falls back to CPU fp32 (slow but works)."""
    if str(DEPTH_PRO_SRC) not in sys.path:
        sys.path.insert(0, str(DEPTH_PRO_SRC))
    import depth_pro

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    attempts = [(device, torch.half)] if device.type == "cuda" else []
    attempts.append((torch.device("cpu"), torch.float32))
    results, todo, last_err = [], list(image_paths), None
    for dev, prec in attempts:
        model = None
        try:
            model, transform = _build_depth_pro(dev, prec)
            while todo:
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                image, _, f_px = depth_pro.load_rgb(str(todo[0]))
                with torch.inference_mode():
                    pred = model.infer(transform(image).to(dev), f_px=f_px)
                depth = pred["depth"].float().cpu().numpy()
                focal = float(pred["focallength_px"])
                peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
                del pred
                results.append((depth, {"device": f"{dev.type} ({'fp16' if prec == torch.half else 'fp32'})",
                                        "estimated_focal_length_px": round(focal, 1), "gpu_peak_gb": round(peak, 2)}))
                todo.pop(0)
                if progress:
                    progress(len(results), len(image_paths))
            del model
            free_gpu()
            return results
        except torch.cuda.OutOfMemoryError as e:  # fall back to CPU for the remaining images
            last_err = str(e)
            model = None
            e = None
            free_gpu()
        except BaseException:
            model = None   # drop the half-built model so the memory is really given back
            free_gpu()
            raise
    raise RuntimeError(f"Depth Pro failed: {last_err}")


class DepthProSession:
    """Keep Depth Pro loaded for several runs: full photos AND zoomed crack crops (app/depth_view.py).
    Same model, weights and maths as run_depth_pro_many (fp16 on GPU, ~3.7 GB peak). If the GPU runs out of
    memory, the model is rebuilt on the CPU (fp32) and the run is repeated."""

    def __init__(self, use_gpu=True):
        if str(DEPTH_PRO_SRC) not in sys.path:
            sys.path.insert(0, str(DEPTH_PRO_SRC))
        cuda = use_gpu and torch.cuda.is_available()
        self.dev = torch.device("cuda" if cuda else "cpu")
        self.prec = torch.half if cuda else torch.float32
        self.model = self.transform = None

    def _ensure(self):
        if self.model is None:
            try:
                self.model, self.transform = _build_depth_pro(self.dev, self.prec)
            except torch.cuda.OutOfMemoryError:
                self._to_cpu()

    def _to_cpu(self):
        self.model = None
        free_gpu()
        self.dev, self.prec = torch.device("cpu"), torch.float32
        self.model, self.transform = _build_depth_pro(self.dev, self.prec)

    def infer(self, image, f_px=None):
        """image: file path or RGB uint8 array. f_px: focal length in pixels of THIS image (a crop keeps the focal
        length of its photo). None = from EXIF if present, else estimated by Depth Pro. Returns (depth m, info)."""
        import depth_pro
        if not isinstance(image, np.ndarray):
            image, _, exif_f = depth_pro.load_rgb(str(image))
            f_px = f_px if f_px is not None else exif_f
        for attempt in (0, 1):
            self._ensure()
            try:
                if self.dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                fp = None if f_px is None else torch.tensor(float(f_px), dtype=torch.float32, device=self.dev)
                with torch.inference_mode():
                    pred = self.model.infer(self.transform(np.ascontiguousarray(image)).to(self.dev), f_px=fp)
                depth = pred["depth"].float().cpu().numpy()
                focal = float(pred["focallength_px"])
                peak = torch.cuda.max_memory_allocated() / 2**30 if self.dev.type == "cuda" else 0.0
                del pred
                return depth, {"device": f"{self.dev.type} ({'fp16' if self.prec == torch.half else 'fp32'})",
                               "estimated_focal_length_px": round(focal, 1), "gpu_peak_gb": round(peak, 2)}
            except torch.cuda.OutOfMemoryError:
                if self.dev.type != "cuda" or attempt:
                    raise
                self._to_cpu()

    def close(self):
        self.model = self.transform = None
        free_gpu()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def crack_depth_stats(depth, mask):
    """Depth inside the crack vs a ring of surrounding surface (method from earlier notebook cell 203)."""
    if not mask.any():
        return {"crack_pixels": 0, "note": "No crack detected - no crack depth statistics."}
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((RING_PX, RING_PX), np.uint8)) > 0
    ring &= ~mask

    def s(v):
        return {"min_m": round(float(v.min()), 4), "mean_m": round(float(v.mean()), 4),
                "median_m": round(float(np.median(v)), 4), "max_m": round(float(v.max()), 4),
                "std_m": round(float(v.std()), 5)}

    cv_, rv = depth[mask], depth[ring]
    diff = float(np.median(cv_) - np.median(rv))
    sigma = 1.4826 * float(np.median(np.abs(rv - np.median(rv))))
    z = diff / sigma if sigma > 1e-12 else None
    return {"crack_pixels": int(mask.sum()), "surrounding_pixels": int(ring.sum()),
            "crack_region": s(cv_), "surrounding_surface": s(rv), "whole_image": s(depth),
            "median_difference_crack_minus_surface_mm": round(diff * 1000, 2),
            "robust_z_score": round(z, 3) if z is not None else None,
            "interpretation": ("No meaningful distance difference between crack and surrounding surface"
                               if z is None or abs(z) < 2 else
                               "Crack region appears farther from camera than surroundings" if diff > 0 else
                               "Crack region appears closer to camera than surroundings")}


def depth_colour_image(depth, mask=None, title="Depth Pro - distance from camera (m)"):
    """Return a BGR image of the colour depth map with a colour bar (and crack outline)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lo, hi = np.percentile(depth, [1, 99])
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=100)
    # single-hue sequential scale (light = near, dark = far); a rainbow scale would suggest false boundaries
    im = ax.imshow(depth, cmap="Blues", vmin=lo, vmax=hi)
    if mask is not None and mask.any():
        ax.contour(mask.astype(np.uint8), levels=[0.5], colors="#f47230", linewidths=1.0)
    ax.set_title(title + " - orange line = crack", fontsize=10)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="metres (light = near, dark = far)")
    fig.tight_layout()
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
