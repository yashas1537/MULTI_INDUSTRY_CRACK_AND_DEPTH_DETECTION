"""Qwen3-VL-2B-Instruct (4-bit) helper: crack description and general text answers.

The model is read from this project's models\\Qwen3-VL-2B-Instruct-sharded\\ folder (weights in 8 shards +
processor/tokenizer files). Only if that folder is missing is it downloaded from Hugging Face (free).
"""
import json
import time
from pathlib import Path

import torch
from PIL import Image

import common
from common import free_gpu

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
# Same model split into 500 MB shards (made by make_qwen_shards.py) - loads reliably with a small page file.
LOCAL_SHARDED = common.MODELS_DIR / "Qwen3-VL-2B-Instruct-sharded"
MODEL_PATH = str(LOCAL_SHARDED) if (LOCAL_SHARDED / "model.safetensors.index.json").exists() else MODEL_ID
MAX_PIXELS = 512 * 512          # images are 512x512 -> ~256 visual tokens each


class QwenVL:
    def __init__(self):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        t = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
                                 llm_int8_skip_modules=["visual", "lm_head"])   # keep vision encoder in fp16
        self.processor = AutoProcessor.from_pretrained(MODEL_PATH)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_PATH, quantization_config=bnb, dtype=torch.float16, device_map="cuda:0").eval()
        self.load_seconds = round(time.time() - t, 1)

    def ask(self, text, images=(), max_new_tokens=500, **gen):
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      **{"repetition_penalty": 1.05, **gen})
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new, skip_special_tokens=True).strip()

    def peak_gb(self):
        return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0

    def close(self):
        del self.model, self.processor
        free_gpu()


def build_crack_prompt(yolo):
    cracks = [{"id": i + 1, **{k: c[k] for k in ("location", "orientation", "approx_length_px",
                                                 "approx_mean_width_px", "area_px", "confidence")}}
              for i, c in enumerate(yolo["cracks"])]
    evidence = {"image_size_px": f'{yolo["width"]}x{yolo["height"]}',
                "number_of_detected_cracks": yolo["crack_count"],
                "total_crack_area_px": yolo["crack_pixels"],
                "crack_area_percent_of_image": yolo["crack_area_percent"],
                "per_crack": cracks}
    return f"""You are an assistant helping with visual screening of a concrete surface for cracks.

Image 1 is the original photo. Image 2 is the same photo with the cracks found by the YOLO
segmentation model coloured red.

YOLO MEASUREMENTS (trusted numbers, do not change them; sizes are in pixels, not millimetres):
{json.dumps(evidence, indent=2)}

RULES:
- Base your answer on what you can see in the images and on the YOLO numbers above.
- Do not invent measurements in millimetres; real size is unknown without a scale.
- Physical crack depth cannot be seen or measured from a photo. Do not mention or guess depth.
- If something is unclear, say so.

Write a short inspection description with these headings:
1. Location - where the cracks are in the image.
2. Shape - straight, curved, branched, continuous or broken.
3. Size - length and width in pixels, using the YOLO numbers.
4. Orientation - horizontal, vertical or diagonal.
5. Severity - give an indicative visual severity (Low / Medium / High) and the reason, based only on
   number, length, width and pattern of the cracks. This is an AI screening opinion only, not an
   engineering decision.
6. Note - one sentence saying a qualified inspector should confirm with a suitable test.
"""


def describe_cracks(vlm, image_path, overlay_path, yolo, max_new_tokens=500):
    prompt = build_crack_prompt(yolo)
    images = []
    for p in (image_path, overlay_path):
        im = Image.open(p).convert("RGB")
        scale = (MAX_PIXELS / (im.width * im.height)) ** 0.5
        if scale < 1:   # keep big photos small so they fit in 4 GB GPU memory
            im = im.resize((max(32, int(im.width * scale)), max(32, int(im.height * scale))), Image.LANCZOS)
        images.append(im)
    t = time.time()
    answer = vlm.ask(prompt, images, max_new_tokens=max_new_tokens)
    return prompt, answer, round(time.time() - t, 1)
