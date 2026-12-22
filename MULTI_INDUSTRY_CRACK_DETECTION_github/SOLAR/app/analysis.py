"""SOLAR analysis engine: image or video -> YOLO11 boxes (6 classes) -> Depth Pro (inside boxes + panel tilt)
-> RAG + Qwen3-VL (solar prompts) -> fact-check -> record.

Models are loaded ONE AT A TIME and GPU memory is freed between them (4 GB GPU, small page file).
The web app never imports PyTorch: analyses run in a separate worker process (app/worker.py).
"""
import json
import re
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(APP))

from fact_check import fact_check  # noqa: E402
from severity import LEVEL_ORDER, classify, load_rules, worst  # noqa: E402
from solar_detect import CLASS_MEANING, draw_boxes, summary_text  # noqa: E402
from storage import CONFIG, new_report_id, now, report_folder, save_new_report  # noqa: E402

SEV_COLOURS = {"None": "#9c9c9c", "Low": "#0aac23", "Medium": "#fbb315", "High": "#f18a59", "Critical": "#dc3c3d"}

MODELS = {
    "detection": (f"YOLO11s detection - {Path(CONFIG['yolo_checkpoint']).name} (solar panel defect model, 6 classes, "
                  f"trained on the user's own solar dataset)"),
    "depth": "Apple Depth Pro - models\\depth_pro.pt (fp16 on GPU)",
    "vision_language": "Qwen/Qwen3-VL-2B-Instruct, 4-bit NF4 (local sharded copy in the project models folder)",
    "rag": "intfloat/e5-small-v2 embeddings + FAISS (CPU), SOLAR documents only",
    "severity_rules": None,
}


class FriendlyError(Exception):
    """An error with a simple message for the user."""


def _pil():
    from PIL import Image
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:
        pass
    return Image


def image_format(path):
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
    ext = Path(path).suffix.lower()
    if ext in CONFIG["video_types"]:
        return "video"
    if ext in CONFIG["image_types"] or image_format(path):
        return "image"
    if _is_video(path):
        return "video"
    return None


def friendly(exc):
    s = str(exc)
    if isinstance(exc, FriendlyError):
        return s
    if "out of memory" in s.lower() or "OutOfMemory" in type(exc).__name__:
        return ("The graphics card ran out of memory. Close other programs that use the GPU (games, video "
                "editors, other AI tools) and try again, or try a smaller image / shorter video.")
    if "not enough memory" in s.lower() or isinstance(exc, MemoryError):
        return "The computer ran out of memory (RAM). Close other programs (web browser tabs, other apps) and try again."
    if "1455" in s or "paging file" in s.lower():
        return ("Windows ran out of memory (the 'paging file' is too small because drive C: is almost full). "
                "Close other programs, free some space on C:, and try again.")
    if "no space" in s.lower() or "not enough space" in s.lower() or getattr(exc, "errno", None) == 28:
        return "The disk is full. Free some space and try again."
    return f"Something went wrong: {s}"


# ----------------------------------------------------------------------------- image / video helpers
def _pil_to_bgr(path):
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
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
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
    p = Path(path)
    info = {"format": image_format(p), "frames": 1}
    try:
        with _pil().open(p) as im:
            info["frames"] = getattr(im, "n_frames", 1)
    except Exception:
        pass
    if p.suffix.lower() in BROWSER_IMAGES and info["frames"] == 1:
        return str(p), info
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("preview_*.png"):
        if time.time() - old.stat().st_mtime > 3600:
            old.unlink(missing_ok=True)
    out = folder / f"preview_{int(time.time() * 1000)}.png"
    cv2.imwrite(str(out), _load_image(p))
    return str(out), info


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


def _annotate(img, text, level):
    out = img.copy()
    col = tuple(int(SEV_COLOURS.get(level, "#9c9c9c")[i:i + 2], 16) for i in (5, 3, 1))
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (25, 25, 25), -1)
    cv2.rectangle(out, (0, 0), (8, 30), col, -1)
    cv2.putText(out, text, (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _even(img):
    h, w = img.shape[:2]
    return img[: h - h % 2, : w - w % 2]


# ----------------------------------------------------------------------------- stage 1: detection
def detect_image(img, model, rules):
    from solar_detect import detect
    _, info = detect(model, img, CONFIG["yolo_confidence"])
    return info, classify(info, rules)


def _rank(sev, info):
    return (LEVEL_ORDER.index(sev["level"]), info["defect_count"], info["defect_area_percent"])


def detect_video(path, folder, fps_sample, model, rules, progress):
    meta = video_meta(path)
    step_s = 1.0 / max(0.1, min(fps_sample, CONFIG["video_max_fps"]))
    times = list(np.arange(0, meta["duration_s"], step_s))
    want = sorted({min(meta["frames"] - 1, int(round(t * meta["fps"]))) for t in times})
    cap = cv2.VideoCapture(str(path))
    frames, writer, idx, k = [], None, 0, 0
    import imageio_ffmpeg
    out_path = folder / "overlay_video.mp4"
    best = {}
    while k < len(want):
        if not cap.grab():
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
            info, sev = detect_image(img, model, rules)
            t = idx / meta["fps"]
            frames.append({"frame": idx, "time_s": round(t, 2), "crack_count": info["defect_count"],
                           "defect_count": info["defect_count"], "classes": info["class_counts"],
                           "area_pct": info["defect_area_percent"], "level": sev["level"], "score": sev["score"]})
            if info["defect_count"]:
                best[idx] = (img, info, sev)
                if len(best) > 12:
                    del best[min(best, key=lambda i: _rank(best[i][2], best[i][1]))]
            ann = _annotate(draw_boxes(img, info), f"t={t:5.1f}s  defects={info['defect_count']}  severity={sev['level']}",
                            sev["level"])
            if writer is None:
                writer = imageio_ffmpeg.write_frames(str(out_path), (ann.shape[1], ann.shape[0]),
                                                     fps=max(1.0, 1.0 / step_s), codec="libx264",
                                                     pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                                                     macro_block_size=2, quality=7)
                writer.send(None)
            writer.send(np.ascontiguousarray(ann[:, :, ::-1]).tobytes())
            k += 1
            if progress:
                progress(0.05 + 0.25 * k / len(want), f"Checking video frames for defects ({k}/{len(want)})")
        idx += 1
    cap.release()
    if writer is not None:
        writer.close()
    if not frames:
        raise FriendlyError("No frames could be read from this video.")
    cands = sorted(best.items(), key=lambda kv: _rank(kv[1][2], kv[1][1]), reverse=True)
    top, gap = [], CONFIG["video_min_gap_seconds"] * meta["fps"]
    for i, v in cands:
        if all(abs(i - j) >= gap for j, _ in top):
            top.append((i, v))
        if len(top) == CONFIG["video_top_frames"]:
            break
    top.sort(key=lambda kv: kv[0])
    return meta, frames, top, out_path


def timeline_chart(frames, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    t = [f["time_s"] for f in frames]
    a = [f["defect_count"] for f in frames]
    c = [SEV_COLOURS[f["level"]] for f in frames]
    width = (t[1] - t[0]) * 0.8 if len(t) > 1 else 0.8
    fig, ax = plt.subplots(figsize=(10, 2.8), dpi=110)
    ax.bar(t, a, width=width, color=c, edgecolor="white", linewidth=1)
    ax.set_xlabel("Time in video (s)", color="#666666")
    ax.set_ylabel("Defect boxes", color="#666666")
    ax.set_title("Defects per sampled frame (colour = rule-based severity)", fontsize=10, color="#191919")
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


# ----------------------------------------------------------------------------- AI text prompts (SOLAR)
def _types(items):
    return sorted({d["class"] for it in items for d in it["yolo"]["defects"]})


def causes_question(items):
    return (f"What causes these solar panel problems and how do they affect power output: {', '.join(_types(items))}? "
            "For example soiling, dust, bird droppings, snow cover, hail or impact damage, glass breakage, cell cracks, "
            "hot spots, discolouration or delamination.")


def repair_question(items):
    return (f"How should a solar PV module with {', '.join(_types(items))} be inspected (visual inspection, thermal "
            "infrared imaging, electroluminescence, I-V curve), cleaned, repaired or replaced, and what safety steps apply?")


def _ctx(hits):
    return "\n\n".join(f"[{n}] ({h['source']}, page {h['page']})\n{h['text']}" for n, h in enumerate(hits, 1))


def _evidence(info):
    return {"image_size_px": f"{info['width']}x{info['height']}", "number_of_defect_boxes": info["defect_count"],
            "healthy_panel_boxes": info.get("healthy_panel_boxes", 0), "defects_by_type": info["class_counts"],
            "per_defect": [{k: d[k] for k in ("n", "class", "location", "box_area_pct", "confidence")}
                           for d in info["defects"]]}


def describe_prompt(info):
    types = sorted(info["class_counts"])
    meaning = "\n".join(f"- {c}: {CLASS_MEANING[c]}" for c in types)
    return f"""You are an assistant helping with visual screening of SOLAR PANELS (photovoltaic modules).

Image 1 is the original photo. Image 2 is the same photo with the defects found by the YOLO detection model drawn
as coloured boxes, each labelled with its number and type.

YOLO DETECTIONS (trusted, do not change them):
{json.dumps(_evidence(info), indent=2)}

MEANING OF THE DEFECT TYPES:
{meaning}

RULES:
- Base your answer on what you can see and on the YOLO detections above.
- Do not give numbers for power loss, efficiency or money. Say the effect only in general words.
- Do not guess crack depth, temperatures or hot spots: a normal photo cannot show them.
- If something is unclear, say so.

Write a short inspection description with these headings:
1. What is seen - for each defect type, what it looks like on this photo.
2. Location - where on the panel(s) the defects are.
3. Likely causes - one short possible cause per defect type (possible, not confirmed).
4. Effect on power output - general effect only (for example "shading reduces output"), no numbers.
5. Severity - an indicative visual severity (Low / Medium / High) and the reason. Soiling (dust, bird droppings,
   snow) is usually a cleaning task; broken glass or damaged cells is more serious.
6. Note - one sentence saying a qualified PV technician should confirm on site.
"""


def causes_prompt(item, hits):
    return f"""You help a solar-panel inspector think about WHY the defects on this panel may have formed and how they
affect power output. The image is the photo of the panel(s).

YOLO DETECTIONS:
{json.dumps(_evidence(item['yolo']), indent=2)}

DOCUMENT PASSAGES:
{_ctx(hits)}

TASK: For each defect type found, list 1 or 2 POSSIBLE causes and the general effect on power output.
Write each as one numbered line in this form:
<Defect type> - possible cause - general effect on output - what to check to confirm it [source number]
RULES:
- Use the passages for general facts and cite them with [n]. Do not invent sources.
- Give a number (for example a % loss) ONLY if it is written in a passage, and cite that passage.
- Write "possible - needs expert confirmation" at the end of every line.
- Do not mention crack depth.
"""


def repair_prompt(hits, items):
    return f"""You give inspection, cleaning and repair guidance for solar PV modules using ONLY the numbered sources below.

SOURCES:
{_ctx(hits)}

DEFECTS SEEN ON THE PHOTO: {', '.join(_types(items))}

Write three parts with these headings: "Inspection to confirm", "Cleaning, repair or replacement", "Safety steps".
- Each part has at most 5 numbered steps in simple English. Do not repeat a step.
- End EVERY step with the number of the source it came from in square brackets, e.g. [2].
- If the sources do not cover something, write "not covered by the sources".
"""


def tidy_causes(text, types, per_type=2, max_lines=8):
    """The small 2B model often writes far too many cause lines and stops mid-line. Keep at most `per_type`
    lines per defect type (cited lines first), drop a cut-off last line, and make sure every line ends with
    'possible - needs expert confirmation'."""
    keep, count = [], {}
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in lines:
        body = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", l)
        if len(body.split()) < 6:                      # heading or cut-off fragment
            continue
        t = next((c for c in types if body.lower().startswith(c.lower()) or f"**{c.lower()}" in body.lower()[:40]),
                 "other")
        if count.get(t, 0) >= per_type or len(keep) >= max_lines:
            continue
        count[t] = count.get(t, 0) + 1
        if "expert confirmation" not in body.lower():
            body = body.rstrip() + " (possible - needs expert confirmation)"
        keep.append(f"{len(keep) + 1}. {body}")
    return "\n".join(keep) if keep else text


def severity_of(text):
    for line in text.splitlines():
        if "severity" in line.lower():
            m = re.search(r"\b(low|medium|moderate|high)\b", line, re.I)
            if m:
                return {"moderate": "Medium"}.get(m.group(1).lower(), m.group(1).capitalize())
    return "Not stated"


def _clean(text, keep_from=None, mark_uncited=False):
    from rag_module import _dedupe_lines
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", s):
            continue
        if re.fullmatch(r"(\[\d+\][,\s]*)+\.?", s) and lines:
            lines[-1] = lines[-1].rstrip() + " " + s
            continue
        if lines and s and lines[-1].strip() and not re.match(r"^([-*•]|\d+[.)]|\*\*|#)", s) \
                and re.match(r"^\s*([-*•]|\d+[.)])", lines[-1]) and not lines[-1].rstrip().endswith((".", "]", ":")):
            lines[-1] = lines[-1].rstrip() + " " + s
            continue
        lines.append(ln)
    text = _dedupe_lines("\n".join(lines))
    if mark_uncited:
        text = "\n".join(l + " *(no source — check)*" if re.match(r"^\s*([-*•]|\d+[.)])\s+\S", l)
                         and not re.search(r"\[\d+\]|fact-check", l) else l for l in text.splitlines())
    if keep_from:
        m = re.search(rf"^\W*{keep_from}", text, re.I | re.M)
        if m and m.start() > 0:
            text = text[m.start():]
    return text.strip()


# ----------------------------------------------------------------------------- quick mode texts (no Qwen)
_CAUSE_WORDS = ["soiling", "dust", "bird", "snow", "hail", "impact", "glass", "breakage", "crack", "hot spot",
                "shading", "discolo", "delamination", "power", "output", "loss"]
_REPAIR_WORDS = ["inspect", "inspection", "visual", "thermograph", "infrared", "electroluminescence", "i-v", "clean",
                 "cleaning", "replace", "repair", "safety", "monitor"]


def _best_sentences(text, words, n=2, max_words=55):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if 6 <= len(s.split()) <= 60]
    scored = sorted(range(len(sents)), key=lambda i: -sum(w in sents[i].lower() for w in words))[:n]
    out = " ".join(sents[i] for i in sorted(scored))
    w = out.split()
    return " ".join(w[:max_words]) + (" …" if len(w) > max_words else "")


def quick_description(it):
    y, sev = it["yolo"], it["severity"]
    lines = ["*Written automatically from the YOLO detections (quick mode: the AI text model is not used on "
             "this laptop).*", ""]
    n = 0
    for c, k in y["class_counts"].items():
        n += 1
        locs = sorted({d["location"] for d in y["defects"] if d["class"] == c})
        lines.append(f"{n}. **{c}** × {k} — {CLASS_MEANING[c]}; found in: {', '.join(locs)}; "
                     f"covers about {y['class_area_pct'].get(c, 0)} % of the picture.")
    lines += [f"{n + 1}. **Severity** – rule-based: **{sev['level']}**.",
              f"{n + 2}. **Note** – a qualified PV technician should confirm on site (thermal camera / "
              "electroluminescence / I-V curve for hidden faults)."]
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
    from common import DEPTH_NOTE, free_gpu, load_yolo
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
    rec = {"id": rid, "created_at": now(), "file_name": src.name, "media_type": mt, "sector": "solar",
           "settings": {"yolo_confidence": CONFIG["yolo_confidence"], "video_fps_sample": fps_sample if mt == "video" else None,
                        "severity_rules_version": rules.get("version")},
           "models": {**MODELS, "severity_rules": f"app/severity_rules.json v{rules.get('version')}"},
           "depth_note": DEPTH_NOTE, "items": [], "warnings": []}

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

    # ---- 1. detection
    prog(0.02, "Loading the solar defect detector (YOLO11)")
    model = load_yolo(ROOT / CONFIG["yolo_checkpoint"])
    try:
        if mt == "image":
            img = _load_image(src)
            info, sev = detect_image(img, model, rules)
            chosen = [("Image", None, img, info, sev)]
            prog(0.3, f"Found {info['defect_count']} defect(s)")
        else:
            meta, frames, top, vid = detect_video(src, folder, fps_sample, model, rules, prog)
            rec["video"] = {"meta": meta, "frames": frames, "overlay_video": vid.name,
                            "frames_with_cracks": sum(1 for f in frames if f["defect_count"]),
                            "sampled_fps": round(1.0 / (1.0 / max(0.1, min(fps_sample, CONFIG["video_max_fps"]))), 2)}
            timeline_chart(frames, folder / "timeline.png")
            rec["video"]["timeline_png"] = "timeline.png"
            chosen = [(f"Frame at {i / meta['fps']:.1f} s", round(i / meta["fps"], 2), *v) for i, v in top]
    finally:
        del model
        free_gpu()

    for k, (label, t, img, info, sev) in enumerate(chosen, 1):
        cv2.imwrite(str(folder / f"item{k}_original.png"), img)
        cv2.imwrite(str(folder / f"item{k}_overlay.png"), draw_boxes(img, info))
        rec["items"].append({"k": k, "label": label, "time_s": t, "original": f"item{k}_original.png",
                             "overlay": f"item{k}_overlay.png", "yolo": {**info, "image": label},
                             "severity": sev, "pattern": summary_text(info)})
    defect_items = [it for it in rec["items"] if it["yolo"]["defect_count"] > 0]

    # ---- 3a. RAG search (CPU) in a background thread while Depth Pro uses the GPU
    rag_job = None
    if defect_items:
        from concurrent.futures import ThreadPoolExecutor
        rec["causes"] = {"question": causes_question(defect_items)}
        rec["repair"] = {"question": repair_question(defect_items)}

        def _rag():
            from rag_module import Retriever
            r = Retriever()
            kk = CONFIG["rag_hits_per_question"]
            return (r.search(rec["causes"]["question"], k=kk, group="causes"),
                    r.search(rec["repair"]["question"], k=kk, group="inspection_repair"))
        rag_pool = ThreadPoolExecutor(max_workers=1)
        rag_job = rag_pool.submit(_rag)

    # ---- 2. depth (inside boxes + panel tilt)
    import solar_depth
    if defect_items and plan["depth"] != "off":
        prog(0.35, "Estimating camera distance and panel tilt with Depth Pro " +
             ("(about 10 s per image)" if plan["depth"] == "gpu" else "on the processor (slow: 1-3 min per image)"))
        from common import DepthProSession
        with DepthProSession(use_gpu=plan["depth"] == "gpu") as dp:
            for i, it in enumerate(defect_items, 1):
                img = cv2.imread(str(folder / it["original"]))
                depth, dinfo = dp.infer(folder / it["original"])
                np.save(folder / f"item{it['k']}_depth.npy", depth.astype(np.float16))
                try:
                    it["depth"] = {"run": dinfo, **solar_depth.build(folder, it, img, it["yolo"], depth,
                                                                      dinfo["estimated_focal_length_px"])}
                except Exception as e:  # noqa: BLE001 - depth is extra; never stop the analysis
                    import traceback
                    traceback.print_exc()
                    rec["warnings"].append(f"Depth pictures could not be made: {e}")
                prog(0.35 + 0.15 * i / len(defect_items), f"Depth Pro: image {i} of {len(defect_items)} done")
        free_gpu()
    if plan["depth"] != "off":
        for it in rec["items"]:
            if it["yolo"]["defect_count"] == 0:
                img = cv2.imread(str(folder / it["original"]))
                cv2.imwrite(str(folder / f"item{it['k']}_depth_none.png"), solar_depth.no_defect_image(img))
                it["depth"] = {"none_png": f"item{it['k']}_depth_none.png", "text": solar_depth.NO_DEFECT}

    # ---- 3. RAG results, then 4. Qwen
    if defect_items:
        prog(0.52, "Searching the solar documents (RAG)")
        from rag_module import CLOSING
        rec["causes"]["hits"], rec["repair"]["hits"] = rag_job.result()
        rag_pool.shutdown()
        import gc
        gc.collect()

    if defect_items and not plan["qwen"]:
        prog(0.8, "Writing the report texts (quick mode)")
        for it in defect_items:
            it["description"] = quick_description(it)
            it["ai_severity"] = "Not assessed"
        rec["causes"]["text"] = quick_rag_text(
            rec["causes"]["hits"], _CAUSE_WORDS,
            "Quick mode: passages about common causes of these solar panel problems from the documents. They are "
            "general information, not a diagnosis of this panel.")
        rec["repair"]["text"] = quick_rag_text(
            rec["repair"]["hits"], _REPAIR_WORDS,
            "Quick mode: inspection, cleaning and repair passages from the documents.") + "\n\n" + CLOSING

    if defect_items and plan["qwen"]:
        prog(0.58, "Loading the vision-language model Qwen3-VL (about 15 s)")
        from PIL import Image
        from vlm_module import MAX_PIXELS, QwenVL

        def small(p):
            im = Image.open(p).convert("RGB")
            sc = (MAX_PIXELS / (im.width * im.height)) ** 0.5
            return im.resize((max(32, int(im.width * sc)), max(32, int(im.height * sc)))) if sc < 1 else im
        vlm = QwenVL()
        try:
            n = len(defect_items)
            for i, it in enumerate(defect_items, 1):
                prog(0.6 + 0.2 * (i - 1) / n, f"Qwen: describing image {i} of {n}")
                text = vlm.ask(describe_prompt(it["yolo"]), [small(folder / it["original"]), small(folder / it["overlay"])],
                               max_new_tokens=550)
                it["ai_severity"] = severity_of(text)
                text, corr = fact_check(_clean(text), "description")
                it["description"], it["description_corrections"] = text, corr
            worst_item = max(defect_items, key=lambda x: _rank(x["severity"], x["yolo"]))
            prog(0.82, "Qwen: suggesting possible causes and effect on output")
            txt = vlm.ask(causes_prompt(worst_item, rec["causes"]["hits"]), [small(folder / worst_item["original"])],
                          max_new_tokens=450, repetition_penalty=1.1, no_repeat_ngram_size=12)
            txt = tidy_causes(_clean(txt), _types([worst_item]))
            rec["causes"]["text"], rec["causes"]["corrections"] = fact_check(_clean(txt, mark_uncited=True), "causes")
            rec["causes"]["based_on"] = worst_item["label"]
            prog(0.9, "Qwen: writing inspection, cleaning and repair guidance")
            txt = vlm.ask(repair_prompt(rec["repair"]["hits"], defect_items), max_new_tokens=600,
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
        count = rec["items"][0]["yolo"]["defect_count"]
        rule_sev = rec["items"][0]["severity"]["level"]
        classes = rec["items"][0]["yolo"]["class_counts"]
    else:
        count = max((f["defect_count"] for f in rec["video"]["frames"]), default=0)
        rule_sev = worst([f["level"] for f in rec["video"]["frames"]])
        classes = {}
        for f in rec["video"]["frames"]:
            for c, k in f["classes"].items():
                classes[c] = max(classes.get(c, 0), k)
    rec["overall"] = {"crack_count": count, "defect_count": count, "classes": classes, "rule_severity": rule_sev,
                      "ai_severity": worst([it.get("ai_severity", "None") for it in defect_items
                                            if it.get("ai_severity") in LEVEL_ORDER]) if defect_items else "None",
                      "no_crack": not defect_items, "no_defect": not defect_items}
    if defect_items and not plan["qwen"]:
        rec["overall"]["ai_severity"] = "Not assessed"
    if mt == "video":
        rec["overall"]["count_note"] = "highest number of defects seen in one sampled frame"
    rec["processing_seconds"] = round(time.time() - t0, 1)

    prog(0.95, "Saving the report (HTML + PDF)")
    save_new_report(rec)
    from report import write_report_files
    write_report_files(rec["id"])
    prog(1.0, "Done")
    return rec
