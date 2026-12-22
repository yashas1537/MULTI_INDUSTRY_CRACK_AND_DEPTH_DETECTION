"""Analysis engine for the web app: image or video -> YOLO -> Depth Pro -> RAG + Qwen -> fact-check -> record.

Reuses the existing pipeline code (pipeline/common.py, vlm_module.py, rag_module.py, run_pipeline.py).
Models are loaded ONE AT A TIME and GPU memory is freed between them (4 GB GPU, small page file).
"""
import json
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(APP))

# NOTE: pipeline/common.py (which loads PyTorch, ~1.5 GB of memory) is imported only inside the functions that
# run the models. The web app itself never loads it: analyses run in a separate worker process (app/worker.py).
from fact_check import fact_check  # noqa: E402
from severity import LEVEL_ORDER, classify, crack_metrics, load_rules, worst  # noqa: E402
from storage import CONFIG, new_report_id, now, report_folder, save_new_report  # noqa: E402

# Severity status colours (fixed status palette; always shown together with the text label)
SEV_COLOURS = {"None": "#9c9c9c", "Low": "#0aac23", "Medium": "#fbb315", "High": "#f18a59", "Critical": "#dc3c3d"}

MODELS = {
    "detection": (f"YOLO11s-seg - {Path(CONFIG['yolo_checkpoint']).name} (concrete crack model, trained on "
                  f"CrackSeg9k concrete-wall images)"),
    "depth": "Apple Depth Pro - models\\depth_pro.pt (fp16 on GPU)",
    "vision_language": "Qwen/Qwen3-VL-2B-Instruct, 4-bit NF4 (local sharded copy in the project models folder)",
    "rag": "intfloat/e5-small-v2 embeddings + FAISS (CPU)",
    "severity_rules": None,   # filled at run time
}


class FriendlyError(Exception):
    """An error with a simple message for the user."""


def _pil():
    """Pillow with the extra HEIC/HEIF reader switched on (AVIF, WebP, TIFF, JPEG 2000 ... are built in)."""
    from PIL import Image
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:
        pass
    return Image


def image_format(path):
    """Return the picture format name (e.g. 'WEBP', 'HEIF') if Pillow can read this file, else None."""
    try:
        with _pil().open(path) as im:
            return im.format or "IMAGE"
    except Exception:
        return None


def _is_video(path):
    try:
        cap = cv2.VideoCapture(str(path))
        ok = cap.isOpened() and (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > 1 and (cap.get(cv2.CAP_PROP_FPS) or 0) > 0
        cap.release()
        return ok
    except Exception:
        return False


def media_type(path):
    """'image', 'video' or None. Known extensions first; otherwise the file content decides
    (so pictures with an unusual or missing extension, e.g. downloaded from a website, still work)."""
    ext = Path(path).suffix.lower()
    if ext in CONFIG["video_types"]:
        return "video"
    if ext in CONFIG["image_types"] or image_format(path):
        return "image"
    if _is_video(path):
        return "video"
    return None


def friendly(exc):
    """Turn technical errors into simple English."""
    s = str(exc)
    if isinstance(exc, FriendlyError):
        return s
    if "out of memory" in s.lower() or "OutOfMemory" in type(exc).__name__:
        return ("The graphics card ran out of memory. Close other programs that use the GPU (games, video "
                "editors, other AI tools) and try again, or try a smaller image / shorter video.")
    if "not enough memory" in s.lower() or isinstance(exc, MemoryError):
        return ("The computer ran out of memory (RAM). Close other programs (web browser tabs, other apps) "
                "and try again.")
    if "1455" in s or "paging file" in s.lower():
        return ("Windows ran out of memory (the 'paging file' is too small because drive C: is almost full). "
                "Close other programs, free some space on C:, and try again.")
    if "no space" in s.lower() or "not enough space" in s.lower() or getattr(exc, "errno", None) == 28:
        return "The disk is full. Free some space (on the drive of the project folder for app data, on C: for Windows) and try again."
    return f"Something went wrong: {s}"


# ----------------------------------------------------------------------------- helpers
def _pil_to_bgr(path):
    """Read any picture Pillow understands -> 8-bit BGR array (first frame of GIF/animated WebP,
    phone rotation (EXIF) applied, transparent parts put on white, 16-bit/float images scaled to 0-255)."""
    from PIL import ImageOps
    Image = _pil()
    with Image.open(path) as im:
        im.seek(0)
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass
        if im.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
            a = np.asarray(im, dtype=np.float32)
            lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
            a = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            im = Image.fromarray(a)
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        rgb = np.asarray(im.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _load_image(path):
    img = None
    if Path(path).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)      # same reader as before for the usual types
    if img is None:
        try:
            img = _pil_to_bgr(path)
        except Exception:
            img = None
    if img is None:
        raise FriendlyError("This image could not be opened. It may be damaged or not a real image file.")
    m = CONFIG["max_image_side_px"]
    if max(img.shape[:2]) > m:
        s = m / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img


BROWSER_IMAGES = (".jpg", ".jpeg", ".jfif", ".pjpeg", ".pjp", ".png", ".apng", ".gif", ".webp", ".bmp", ".avif")


def preview_image(path, folder):
    """Web browsers cannot show some formats (HEIC, TIFF, PSD, ...). For those, save a PNG copy for the
    preview only (the analysis still reads the original file). Returns (preview_path, info_dict)."""
    p = Path(path)
    info = {"format": image_format(p), "frames": 1}
    try:
        with _pil().open(p) as im:
            info["frames"] = getattr(im, "n_frames", 1)
    except Exception:
        pass
    if p.suffix.lower() in BROWSER_IMAGES and info["frames"] == 1:   # animated: show the analysed 1st frame
        return str(p), info
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("preview_*.png"):          # keep only recent previews
        if time.time() - old.stat().st_mtime > 3600:
            old.unlink(missing_ok=True)
    out = folder / f"preview_{int(time.time() * 1000)}.png"
    img = _load_image(p)
    cv2.imwrite(str(out), img)
    return str(out), info


def density_heatmap(img, mask):
    """Crack-density map from the REAL YOLO mask: share of crack pixels in a moving window
    (1/8 of the short side), colour JET over a grey copy of the photo. Returns (BGR image, max density %)."""
    h, w = mask.shape
    win = max(9, (min(h, w) // 8) | 1)
    dens = cv2.blur(mask.astype(np.float32), (win, win))          # 0..1 = share of crack pixels in the window
    peak = float(dens.max())
    grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if peak <= 0:
        return grey, 0.0
    col = cv2.applyColorMap(np.uint8(np.clip(dens / peak, 0, 1) * 255), cv2.COLORMAP_JET)
    alpha = np.clip(dens / peak, 0, 1)[..., None] * 0.65
    out = np.uint8(grey * (1 - alpha) + col * alpha)
    txt = f"crack density  max {100 * peak:.1f}% of a {win}px window"
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out, round(100 * peak, 2)


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FriendlyError("This video could not be opened. Try converting it to MP4 (H.264).")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or n <= 0:
        raise FriendlyError("The length of this video could not be read. Try converting it to MP4 (H.264).")
    return {"fps": round(fps, 3), "frames": n, "duration_s": round(n / fps, 2), "width": w, "height": h}


def check_upload(path):
    """Return (media_type, message). message is None when the file is OK."""
    if not path:
        return None, "Please choose an image or a video first."
    p = Path(path)
    mt = media_type(p)
    if mt is None:
        return None, (f"This file ('{p.suffix or 'no extension'}') is not a picture or video that the app can read. "
                      "Drawings (SVG), PDFs and documents are not supported — please use a photo "
                      "(JPG, PNG, WebP, HEIC, TIFF, AVIF, GIF, BMP …) or a video (MP4, MOV, AVI, MKV, WebM …).")
    if p.stat().st_size > CONFIG["max_upload_mb"] * 2**20:
        return None, f"The file is larger than {CONFIG['max_upload_mb']} MB. Please upload a smaller file."
    if mt == "image" and image_format(p) is None and cv2.imread(str(p), cv2.IMREAD_COLOR) is None:
        return None, "This image could not be opened. It may be damaged or not a real image file."
    if mt == "video":
        try:
            meta = video_meta(p)
        except FriendlyError as e:
            return None, str(e)
        if meta["duration_s"] > CONFIG["max_video_seconds"]:
            return None, (f"This video is {meta['duration_s']:.0f} seconds long. The limit is "
                          f"{CONFIG['max_video_seconds']} seconds ({CONFIG['max_video_seconds'] // 60} minutes). "
                          "Please cut it shorter and try again.")
    return mt, None


def crack_pattern(metrics, yolo):
    orients = [c["orientation"] for c in yolo["cracks"]]
    if not orients:
        return "no crack"
    if metrics["branch_points"] >= 3:
        return "branched / network of cracks"
    if len(orients) >= 3:
        top = max(set(orients), key=orients.count)
        if orients.count(top) / len(orients) >= 0.7:
            return f"several roughly parallel {top} cracks (possibly one broken crack)"
        return "several cracks in different directions"
    if len(orients) == 1:
        return f"single {orients[0]} crack"
    return f"{len(orients)} cracks ({', '.join(sorted(set(orients)))})"


def _annotate(img, text, level):
    out = img.copy()
    col = tuple(int(SEV_COLOURS.get(level, "#9c9c9c")[i:i + 2], 16) for i in (5, 3, 1))  # hex -> BGR
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (25, 25, 25), -1)
    cv2.rectangle(out, (0, 0), (8, 30), col, -1)
    cv2.putText(out, text, (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _even(img):
    h, w = img.shape[:2]
    return img[: h - h % 2, : w - w % 2]


# ----------------------------------------------------------------------------- stage 1: detection
def detect_image(img, model, rules):
    from common import yolo_on_image
    ms = CONFIG.get("multiscale") or {}
    if ms.get("enabled") and ms.get("tiles") and min(img.shape[:2]) >= 1000:
        from multiscale import multiscale_on_image      # quick fix: whole photo + tiles (big photos only)
        mask, yolo = multiscale_on_image(model, img, CONFIG["yolo_confidence"], ms)
    else:
        mask, yolo = yolo_on_image(model, img, CONFIG["yolo_confidence"])
    metrics = crack_metrics(mask, yolo)
    return mask, yolo, metrics, classify(metrics, rules)


def detect_video(path, folder, fps_sample, model, rules, progress):
    from common import overlay_image
    meta = video_meta(path)
    step_s = 1.0 / max(0.1, min(fps_sample, CONFIG["video_max_fps"]))
    times = list(np.arange(0, meta["duration_s"], step_s))
    want = sorted({min(meta["frames"] - 1, int(round(t * meta["fps"]))) for t in times})
    cap = cv2.VideoCapture(str(path))
    frames, writer, idx, k = [], None, 0, 0
    import imageio_ffmpeg
    out_path = folder / "overlay_video.mp4"
    best_imgs = {}                     # keep only a few candidate frames in memory (RAM is limited)
    while k < len(want):
        ok = cap.grab()
        if not ok:
            break
        if idx == want[k]:
            ok, img = cap.retrieve()
            if not ok:
                break
            ms = CONFIG["video_max_side_px"]
            if max(img.shape[:2]) > ms:
                s = ms / max(img.shape[:2])
                img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            img = _even(img)
            mask, yolo, metrics, sev = detect_image(img, model, rules)
            t = idx / meta["fps"]
            f = {"frame": idx, "time_s": round(t, 2), "crack_count": yolo["crack_count"],
                 "area_pct": yolo["crack_area_percent"], "level": sev["level"], "score": sev["score"]}
            frames.append(f)
            if yolo["crack_count"]:
                best_imgs[idx] = (img, mask, yolo, metrics, sev)
                # keep at most 12 strongest candidates
                if len(best_imgs) > 12:
                    drop = min(best_imgs, key=lambda i: _rank(best_imgs[i][4], best_imgs[i][2]))
                    del best_imgs[drop]
            ann = _annotate(overlay_image(img, mask) if mask.any() else img,
                            f"t={t:5.1f}s  cracks={yolo['crack_count']}  severity={sev['level']}", sev["level"])
            if writer is None:
                writer = imageio_ffmpeg.write_frames(str(out_path), (ann.shape[1], ann.shape[0]),
                                                     fps=max(1.0, 1.0 / step_s), codec="libx264",
                                                     pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                                                     macro_block_size=2, quality=7)
                writer.send(None)
            writer.send(np.ascontiguousarray(ann[:, :, ::-1]).tobytes())
            k += 1
            if progress:
                progress(0.05 + 0.25 * k / len(want), f"Checking video frames for cracks ({k}/{len(want)})")
        idx += 1
    cap.release()
    if writer is not None:
        writer.close()
    if not frames:
        raise FriendlyError("No frames could be read from this video.")
    # choose the top frames: most severe first, at least N seconds apart
    cands = sorted(best_imgs.items(), key=lambda kv: _rank(kv[1][4], kv[1][2]), reverse=True)
    top, gap = [], CONFIG["video_min_gap_seconds"] * meta["fps"]
    for i, v in cands:
        if all(abs(i - j) >= gap for j, _ in top):
            top.append((i, v))
        if len(top) == CONFIG["video_top_frames"]:
            break
    top.sort(key=lambda kv: kv[0])
    return meta, frames, top, out_path


def _rank(sev, yolo):
    return (LEVEL_ORDER.index(sev["level"]), sev["score"], yolo["crack_area_percent"])


def timeline_chart(frames, path):
    """Bar chart: crack area % per sampled frame, coloured by rule-based severity (with legend)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    t = [f["time_s"] for f in frames]
    a = [f["area_pct"] for f in frames]
    c = [SEV_COLOURS[f["level"]] for f in frames]
    width = (t[1] - t[0]) * 0.8 if len(t) > 1 else 0.8
    fig, ax = plt.subplots(figsize=(10, 2.8), dpi=110)
    ax.bar(t, a, width=width, color=c, edgecolor="white", linewidth=1)
    ax.set_xlabel("Time in video (s)", color="#666666")
    ax.set_ylabel("Crack area (% of frame)", color="#666666")
    ax.set_title("Crack area per sampled frame (colour = rule-based severity)", fontsize=10, color="#191919")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    used = [lv for lv in LEVEL_ORDER if any(f["level"] == lv for f in frames)]
    ax.legend(handles=[Patch(color=SEV_COLOURS[lv], label=lv) for lv in used], fontsize=8, frameon=False,
              loc="upper right", ncol=len(used))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- AI text prompts
def causes_question(items):
    pats = "; ".join(sorted({it["pattern"] for it in items}))
    return (f"What causes cracks in concrete such as plastic or drying shrinkage, settlement, thermal movement, "
            f"overload, reinforcement corrosion, alkali-silica reaction or freeze-thaw? Observed: {pats}")


def repair_question(items):
    pats = "; ".join(sorted({it["pattern"] for it in items}))
    return (f"How should a crack in a concrete wall, slab or beam be inspected and measured, how is it repaired "
            f"(for example epoxy injection, routing and sealing), and what safety steps apply? ({pats})")


def _ctx(hits):
    return "\n\n".join(f"[{n}] ({h['source']}, page {h['page']})\n{h['text']}" for n, h in enumerate(hits, 1))


def causes_prompt(item, hits):
    ev = {"number_of_cracks": item["yolo"]["crack_count"], "pattern": item["pattern"],
          "orientations": sorted({c["orientation"] for c in item["yolo"]["cracks"]}),
          "longest_crack_pct_of_image_diagonal": item["metrics"]["longest_length_pct"],
          "widest_crack_px": item["metrics"]["max_width_px"], "branch_points": item["metrics"]["branch_points"]}
    return f"""You help an inspector think about WHY a crack in a concrete surface may have formed.
The image is the photo of the concrete surface (wall, slab, beam, column or similar).

CRACK MEASUREMENTS FROM THE YOLO MODEL (pixels only, no real size known):
{json.dumps(ev, indent=2)}

DOCUMENT PASSAGES:
{_ctx(hits)}

TASK: List 3 to 5 POSSIBLE causes. Choose from: plastic shrinkage, drying shrinkage, settlement (of the ground or of fresh concrete), thermal movement, overload or structural stress, corrosion of the reinforcement, alkali-silica reaction, freeze-thaw damage, or other.
Write each cause as one numbered line in this form:
<Cause> - why it could fit this crack - what to check to confirm it [source number]
RULES:
- Use the passages for general facts and cite them with [n]. Do not invent sources.
- Look at the photo: mention rust stains, spalling, exposed reinforcement, joints or edges only if you can actually see them.
- Write "possible - needs expert confirmation" at the end of every cause.
- None of the causes is confirmed. Do not say which one is certain.
- Do not mention crack depth.
"""


def repair_prompt(hits, items):
    pats = "; ".join(sorted({it["pattern"] for it in items}))
    return f"""You give inspection and repair guidance for a crack in concrete using ONLY the numbered sources below.

SOURCES:
{_ctx(hits)}

CRACK SEEN ON THE PHOTO: {pats}

Write three parts with these headings: "Inspection to confirm", "Repair options", "Safety steps".
- Each part has at most 5 numbered steps in simple English. Do not repeat a step.
- End EVERY step with the number of the source it came from in square brackets, e.g. [2].
- If the sources do not cover something, write "not covered by the sources".
"""


def _clean(text, keep_from=None, mark_uncited=False):
    """Tidy Qwen output: drop duplicates and '---' lines, join lone [n] lines to the step above,
    and (optionally) mark numbered/bulleted steps that have no source number."""
    from rag_module import _dedupe_lines
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", s):
            continue
        if re.fullmatch(r"(\[\d+\][,\s]*)+\.?", s) and lines:
            lines[-1] = lines[-1].rstrip() + " " + s
            continue
        if lines and s and lines[-1].strip() and not re.match(r"^([-*â€¢]|\d+[.)]|\*\*|#)", s) \
                and re.match(r"^\s*([-*â€¢]|\d+[.)])", lines[-1]) and not lines[-1].rstrip().endswith((".", "]", ":")):
            lines[-1] = lines[-1].rstrip() + " " + s      # a step broken over two lines
            continue
        lines.append(ln)
    text = _dedupe_lines("\n".join(lines))
    if mark_uncited:
        text = "\n".join(l + " *(no source â€” check)*" if re.match(r"^\s*([-*â€¢]|\d+[.)])\s+\S", l)
                         and not re.search(r"\[\d+\]|fact-check", l) else l for l in text.splitlines())
    if keep_from:
        m = re.search(rf"^\W*{keep_from}", text, re.I | re.M)
        if m and m.start() > 0:
            text = text[m.start():]
    return text.strip()


# ----------------------------------------------------------------------------- quick mode texts (no Qwen)
# Used on laptops that cannot run Qwen (no NVIDIA GPU). Built only from the YOLO numbers and the document passages.
_CAUSE_WORDS = ["shrinkage", "settlement", "thermal", "temperature", "overload", "load", "corrosion", "reinforcement",
                "alkali", "freeze", "thaw", "restraint", "curing", "volume change"]
_REPAIR_WORDS = ["inspect", "inspection", "crack width", "measure", "epoxy", "injection", "routing", "sealing", "repair",
                 "core", "ultrasonic", "monitor", "safety", "test"]


def _best_sentences(text, words, n=2, max_words=55):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if 6 <= len(s.split()) <= 60]
    scored = sorted(range(len(sents)), key=lambda i: -sum(w in sents[i].lower() for w in words))[:n]
    out = " ".join(sents[i] for i in sorted(scored))
    w = out.split()
    return " ".join(w[:max_words]) + (" …" if len(w) > max_words else "")


def quick_description(it):
    y, sev = it["yolo"], it["severity"]
    n = y["crack_count"]
    cracks = y["cracks"]
    locs = sorted({c["location"] for c in cracks})
    ors = sorted({c["orientation"] for c in cracks})
    longest = max(cracks, key=lambda c: c["approx_length_px"])
    widest = max(cracks, key=lambda c: c["approx_mean_width_px"])
    lines = ["*Written automatically from the YOLO measurements (quick mode: the AI text model is not used on "
             "this laptop).*", "",
             f"1. **Location** – {n} crack{'s' if n != 1 else ''} found, in: {', '.join(locs)}.",
             f"2. **Shape** – pattern: {it['pattern']}.",
             f"3. **Size** – longest crack about {longest['approx_length_px']} px long; widest about "
             f"{widest['approx_mean_width_px']} px wide; cracks cover {y['crack_area_percent']} % of the image "
             f"(sizes in pixels, real size unknown without a scale).",
             f"4. **Orientation** – {', '.join(ors)}.",
             f"5. **Severity** – rule-based: **{sev['level']}**. {sev.get('explanation', '')}",
             "6. **Note** – a qualified inspector should confirm these cracks with a suitable test "
             "(for example crack-width measurement over time, ultrasonic pulse velocity or cores)."]
    return "\n".join(lines)


def quick_rag_text(hits, words, intro, n=4):
    lines = [f"*{intro}*", ""]
    for k, h in enumerate(hits[:n], 1):
        ex = _best_sentences(h.get("text", ""), words)
        if ex:
            lines.append(f"{k}. **{h.get('title', h.get('source', ''))}** (page {h.get('page', '?')}): “{ex}” [{k}]")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- main entry
def analyse(upload_path, fps_sample=None, progress=None):
    """Analyse one upload and save it as a new report (status PENDING). Returns the record dict."""
    from common import (DEPTH_NOTE, crack_depth_stats, depth_colour_image, free_gpu, load_yolo,
                        overlay_image, run_depth_pro_many)
    prog = progress or (lambda f, d="": None)
    mt, msg = check_upload(upload_path)
    if msg:
        raise FriendlyError(msg)
    t0 = time.time()
    src = Path(upload_path)
    rid = new_report_id()
    folder = report_folder(rid)
    shutil.copy2(src, folder / f"upload{src.suffix.lower()}")
    rules = load_rules()
    fps_sample = float(fps_sample or CONFIG["video_default_fps"])
    rec = {"id": rid, "created_at": now(), "file_name": src.name, "media_type": mt,
           "settings": {"yolo_confidence": CONFIG["yolo_confidence"], "video_fps_sample": fps_sample if mt == "video" else None,
                        "severity_rules_version": rules.get("version")},
           "models": {**MODELS, "severity_rules": f"app/severity_rules.json v{rules.get('version')}"},
           "depth_note": DEPTH_NOTE, "items": [], "warnings": []}

    # ---- what can run on THIS laptop (GPU or not, memory) - see hardware.py
    import torch
    import hardware
    plan = hardware.plan(CONFIG, cuda_ok=torch.cuda.is_available())
    rec["run_plan"] = {k: plan[k] for k in ("name", "summary", "device", "depth", "qwen")}
    if plan["depth"] == "off":
        rec["models"]["depth"] = "not used on this laptop (needs an NVIDIA GPU with 3.5 GB+, or depth_on_cpu)"
    elif plan["depth"] == "cpu":
        rec["models"]["depth"] = rec["models"]["depth"].replace("fp16 on GPU", "fp32 on the processor (CPU)")
    if not plan["qwen"]:
        rec["models"]["vision_language"] = "not used on this laptop (needs an NVIDIA GPU) - texts made from YOLO numbers"
    if plan["name"] != "Full":
        rec["warnings"].append(plan["summary"])

    # ---- 1. detection (YOLO, loaded once)
    prog(0.02, "Loading the crack detector (YOLO11)")
    model = load_yolo(ROOT / CONFIG["yolo_checkpoint"])
    try:
        if mt == "image":
            img = _load_image(src)
            mask, yolo, metrics, sev = detect_image(img, model, rules)
            chosen = [("Image", None, img, mask, yolo, metrics, sev)]
            prog(0.3, f"Found {yolo['crack_count']} crack(s)")
        else:
            meta, frames, top, vid = detect_video(src, folder, fps_sample, model, rules, prog)
            rec["video"] = {"meta": meta, "frames": frames, "overlay_video": vid.name,
                            "frames_with_cracks": sum(1 for f in frames if f["crack_count"]),
                            "sampled_fps": round(1.0 / (1.0 / max(0.1, min(fps_sample, CONFIG["video_max_fps"]))), 2)}
            timeline_chart(frames, folder / "timeline.png")
            rec["video"]["timeline_png"] = "timeline.png"
            chosen = [(f"Frame at {i / meta['fps']:.1f} s", round(i / meta["fps"], 2), *v) for i, v in top]
    finally:
        del model
        free_gpu()

    for k, (label, t, img, mask, yolo, metrics, sev) in enumerate(chosen, 1):
        cv2.imwrite(str(folder / f"item{k}_original.png"), img)
        cv2.imwrite(str(folder / f"item{k}_overlay.png"), overlay_image(img, mask))
        cv2.imwrite(str(folder / f"item{k}_mask.png"), mask.astype(np.uint8) * 255)
        rec["items"].append({"k": k, "label": label, "time_s": t, "original": f"item{k}_original.png",
                             "overlay": f"item{k}_overlay.png", "yolo": {**yolo, "image": label},
                             "metrics": metrics, "severity": sev, "pattern": crack_pattern(metrics, yolo)})
        if mask.any():   # crack-density heatmap (from the real mask; nothing simulated)
            hm, peak = density_heatmap(img, mask)
            cv2.imwrite(str(folder / f"item{k}_density.png"), hm)
            rec["items"][-1]["density"] = {"png": f"item{k}_density.png", "max_window_pct": peak}
    crack_items = [it for it in rec["items"] if it["yolo"]["crack_count"] > 0]

    # ---- 3a. RAG search (CPU) runs in a background thread WHILE Depth Pro uses the GPU (saves time)
    rag_job = None
    if crack_items:
        from concurrent.futures import ThreadPoolExecutor
        rec["causes"] = {"question": causes_question(crack_items)}
        rec["repair"] = {"question": repair_question(crack_items)}

        def _rag():
            from rag_module import Retriever
            r = Retriever()
            k = CONFIG["rag_hits_per_question"]
            return (r.search(rec["causes"]["question"], k=k, group="causes"),
                    r.search(rec["repair"]["question"], k=k, group="inspection_repair"))
        rag_pool = ThreadPoolExecutor(max_workers=1)
        rag_job = rag_pool.submit(_rag)

    # ---- 2. depth (Depth Pro, loaded once for all chosen images)
    if crack_items and plan["depth"] != "off":
        prog(0.35, "Estimating camera distance with Depth Pro " +
             ("(about 10 s per image)" if plan["depth"] == "gpu" else "on the processor (slow: 1-3 min per image)"))
        import depth_view
        from common import DepthProSession
        # zoomed crack views: Depth Pro again on a crop around the biggest cracks (each run ~4-7 s on the GPU)
        if plan["depth"] == "gpu":
            n_zoom = CONFIG.get("depth_zoom_cracks_per_image", 3) if mt == "image" else \
                CONFIG.get("depth_zoom_cracks_per_video_frame", 1)
        else:
            n_zoom = CONFIG.get("depth_zoom_cracks_on_cpu", 0)
        n_items = len(crack_items)
        with DepthProSession(use_gpu=plan["depth"] == "gpu") as dp:
            for i, it in enumerate(crack_items, 1):
                k = it["k"]
                img = cv2.imread(str(folder / it["original"]))
                mask = cv2.imread(str(folder / f"item{k}_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
                depth, dinfo = dp.infer(folder / it["original"])
                np.save(folder / f"item{k}_depth.npy", depth.astype(np.float16))
                cv2.imwrite(str(folder / f"item{k}_depth.png"),
                            depth_view.add_warning(depth_colour_image(depth, mask)))
                it["depth"] = {"png": f"item{k}_depth.png", "run": dinfo, "stats": crack_depth_stats(depth, mask)}
                zooms = depth_view.plan_zooms(mask.shape, it["yolo"]["cracks"], n_zoom)
                runs = {}
                for j, (ci, (x0, y0, x1, y1)) in enumerate(zooms, 1):
                    prog(0.35 + 0.15 * (i - 1 + j / (len(zooms) + 1)) / n_items,
                         f"Depth Pro: zoomed view of crack #{ci + 1} ({j} of {len(zooms)})")
                    crop = np.ascontiguousarray(img[y0:y1, x0:x1, ::-1])
                    runs[ci] = ((x0, y0, x1, y1), dp.infer(crop, f_px=dinfo["estimated_focal_length_px"])[0])
                try:
                    it["depth_view"] = depth_view.build(folder, it, img, mask, depth,
                                                        dinfo["estimated_focal_length_px"], runs)
                    it["depth_view"]["zoom_runs"] = len(runs)
                except Exception as e:  # noqa: BLE001 - extra pictures; never stop the analysis
                    import traceback
                    traceback.print_exc()
                    rec["warnings"].append(f"Crack-only depth view could not be made: {e}")
                prog(0.35 + 0.15 * i / n_items, f"Depth Pro: image {i} of {n_items} done")
                try:                                  # estimated mm sizes (rough, see measure.py)
                    import measure
                    it["measure"] = measure.estimate(folder, it)
                except Exception as e:  # noqa: BLE001 - measurements are extra; never stop the analysis
                    rec["warnings"].append(f"Estimated measurements could not be made: {e}")
        free_gpu()
    if plan["depth"] != "off":
        import depth_view
        for it in rec["items"]:
            if it["yolo"]["crack_count"] == 0:
                img = cv2.imread(str(folder / it["original"]))
                cv2.imwrite(str(folder / f"item{it['k']}_depth_none.png"), depth_view.no_crack_image(img))
                it["depth_view"] = {"none_png": f"item{it['k']}_depth_none.png", "text": depth_view.NO_CRACK}

    # ---- 3. RAG search (CPU) then 4. Qwen (GPU, loaded once)
    if crack_items:
        prog(0.52, "Searching the technical documents (RAG)")
        from rag_module import CLOSING
        rec["causes"]["hits"], rec["repair"]["hits"] = rag_job.result()   # re-raises any RAG error here
        rag_pool.shutdown()
        import gc
        gc.collect()

    if crack_items and not plan["qwen"]:
        # quick mode: no AI text model on this laptop -> simple texts from the numbers + document quotes
        prog(0.8, "Writing the report texts (quick mode)")
        for it in crack_items:
            it["description"] = quick_description(it)
            it["ai_severity"] = "Not assessed"
        rec["causes"]["text"] = quick_rag_text(
            rec["causes"]["hits"], _CAUSE_WORDS,
            "Quick mode: passages about common crack causes from the technical documents. They are general "
            "information, not a diagnosis of this crack.")
        rec["repair"]["text"] = quick_rag_text(
            rec["repair"]["hits"], _REPAIR_WORDS,
            "Quick mode: inspection and repair passages from the technical documents.") + "\n\n" + CLOSING

    if crack_items and plan["qwen"]:
        prog(0.58, "Loading the vision-language model Qwen3-VL (about 15 s)")
        from PIL import Image
        from run_pipeline import severity_of
        from vlm_module import QwenVL, describe_cracks
        vlm = QwenVL()
        try:
            n = len(crack_items)
            for i, it in enumerate(crack_items, 1):
                prog(0.6 + 0.2 * (i - 1) / n, f"Qwen: describing crack image {i} of {n}")
                _, text, secs = describe_cracks(vlm, folder / it["original"], folder / it["overlay"], it["yolo"])
                it["ai_severity"] = severity_of(text)
                text, corr = fact_check(_clean(text), "description")
                it["description"] = text
                it["description_corrections"] = corr
            worst_item = max(crack_items, key=lambda x: _rank(x["severity"], x["yolo"]))
            prog(0.82, "Qwen: suggesting possible causes")
            img = Image.open(folder / worst_item["original"]).convert("RGB")
            sc = (512 * 512 / (img.width * img.height)) ** 0.5
            if sc < 1:
                img = img.resize((int(img.width * sc), int(img.height * sc)))
            txt = vlm.ask(causes_prompt(worst_item, rec["causes"]["hits"]), [img], max_new_tokens=450,
                          repetition_penalty=1.1, no_repeat_ngram_size=12)
            rec["causes"]["text"], rec["causes"]["corrections"] = fact_check(_clean(txt, mark_uncited=True), "causes")
            rec["causes"]["based_on"] = worst_item["label"]
            prog(0.9, "Qwen: writing inspection and repair guidance")
            txt = vlm.ask(repair_prompt(rec["repair"]["hits"], crack_items), max_new_tokens=600,
                          repetition_penalty=1.1, no_repeat_ngram_size=12)
            txt = "\n".join(l for l in _clean(txt, "\\**inspection", mark_uncited=True).splitlines()
                            if "qualified inspector or engineer" not in l.lower())
            rec["repair"]["text"], rec["repair"]["corrections"] = fact_check(txt, "repair")
            rec["repair"]["text"] += "\n\n" + CLOSING
            rec["qwen_peak_gb"] = vlm.peak_gb()
        finally:
            vlm.close()
            free_gpu()

    # ---- overall summary
    if mt == "image":
        count = rec["items"][0]["yolo"]["crack_count"]
        rule_sev = rec["items"][0]["severity"]["level"]
    else:
        count = max((f["crack_count"] for f in rec["video"]["frames"]), default=0)
        rule_sev = worst([f["level"] for f in rec["video"]["frames"]])
    rec["overall"] = {"crack_count": count, "rule_severity": rule_sev,
                      "ai_severity": worst([it.get("ai_severity", "None") for it in crack_items
                                            if it.get("ai_severity") in LEVEL_ORDER]) if crack_items else "None",
                      "no_crack": not crack_items}
    if crack_items and not plan["qwen"]:
        rec["overall"]["ai_severity"] = "Not assessed"
    if mt == "video":
        rec["overall"]["count_note"] = "highest number of cracks seen in one sampled frame"
    rec["processing_seconds"] = round(time.time() - t0, 1)

    # ---- save + report files
    prog(0.95, "Saving the report (HTML + PDF)")
    save_new_report(rec)
    from report import write_report_files
    write_report_files(rec["id"])
    prog(1.0, "Done")
    return rec
