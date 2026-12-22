"""Runs ONE analysis in its own Python process, started by the web app (app.py).

Why a separate process: the AI models (YOLO, Depth Pro, Qwen) need a lot of memory. When this process ends,
Windows gets ALL of that memory back - even after an error - so the web app itself stays small and stable.

Usage (normally only called by app.py):
    python app\\worker.py <upload path> <frames per second for videos>
Messages to the app are single lines on stdout starting with '@@WORKER@@ ' followed by JSON.
"""
import json
import sys
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent / "pipeline"))
sys.path.insert(0, str(APP))

TAG = "@@WORKER@@ "


def send(kind, **data):
    print(TAG + json.dumps({"kind": kind, **data}, ensure_ascii=False), flush=True)


def main():
    path = sys.argv[1]
    fps = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].strip() else None
    from analysis import FriendlyError, analyse, friendly
    try:
        rec = analyse(path, fps_sample=fps, progress=lambda f, d="": send("progress", frac=float(f), desc=str(d)))
        send("result", id=rec["id"])
    except FriendlyError as e:
        send("error", message=str(e))
    except BaseException as e:  # noqa: BLE001
        traceback.print_exc()
        send("error", message=friendly(e))


if __name__ == "__main__":
    main()
