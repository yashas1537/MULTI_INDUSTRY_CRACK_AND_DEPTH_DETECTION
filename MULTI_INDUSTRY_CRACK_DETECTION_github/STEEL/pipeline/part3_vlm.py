r"""PART 3 - Qwen3-VL crack description for one Test image.

Run:  .\.venv\Scripts\python.exe pipeline\part3_vlm.py [image_path]
Outputs (results\vlm\): <stem>_prompt.txt, <stem>_description.md, <stem>_vlm.json, <stem>_overlay.png
"""
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, overlay_image, run_yolo  # noqa: E402
from vlm_module import MODEL_ID, QwenVL, describe_cracks  # noqa: E402

OUT = ROOT / "results/vlm"


def main():
    img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "DATASET/Test/images/000001.png"
    OUT.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem

    print("1) YOLO ...")
    mask, yolo = run_yolo(img_path)
    ov = OUT / f"{stem}_overlay.png"
    cv2.imwrite(str(ov), overlay_image(cv2.imread(str(img_path)), mask))
    print(f"   {yolo['crack_count']} cracks, {yolo['crack_area_percent']}% of image")

    print(f"2) Loading {MODEL_ID} in 4-bit (first time downloads ~4 GB) ...")
    vlm = QwenVL()
    print(f"   loaded in {vlm.load_seconds}s")
    prompt, answer, secs = describe_cracks(vlm, img_path, ov, yolo)
    peak = vlm.peak_gb()
    vlm.close()

    (OUT / f"{stem}_prompt.txt").write_text(prompt, encoding="utf-8")
    (OUT / f"{stem}_description.md").write_text(
        f"# Qwen3-VL crack description - {img_path.name}\n\nModel: {MODEL_ID} (4-bit)\n\n{answer}\n", encoding="utf-8")
    (OUT / f"{stem}_vlm.json").write_text(json.dumps(
        {"image": img_path.name, "model": MODEL_ID, "quantization": "4-bit NF4 (vision encoder fp16)",
         "generation_seconds": secs, "gpu_peak_gb": peak, "yolo": yolo, "prompt": prompt, "answer": answer},
        indent=2), encoding="utf-8")
    print(f"\n===== ANSWER ({secs}s, GPU peak {peak} GB) =====\n{answer}")


if __name__ == "__main__":
    main()
