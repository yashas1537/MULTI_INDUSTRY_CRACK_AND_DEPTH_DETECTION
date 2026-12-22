r"""SOLAR_CRACK_AI command-line pipeline (no web page needed):
    image / video -> YOLO11 solar defect boxes -> Depth Pro (inside boxes + tilt) -> RAG + Qwen3-VL -> report.

It runs exactly the same code as the web app (app\analysis.py) and saves a normal report (status PENDING)
in app_data\reports\<report id>\ (report.html + report.pdf), so it also appears in the app's History.

Run:  .venv\Scripts\python.exe pipeline\run_pipeline.py picture1.jpg [picture2.png video.mp4 ...]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "pipeline"))

from text_utils import md_to_html  # noqa: E402,F401  (kept for older imports)


def main(paths):
    from analysis import analyse
    from storage import report_folder
    for p in paths:
        rec = analyse(p, progress=lambda f, d="": print(f"  {int(100 * f):3d}%  {d}", flush=True))
        print(f"{Path(p).name}: {rec['overall']['defect_count']} defect(s) {rec['overall']['classes']} -> "
              f"severity {rec['overall']['rule_severity']}; report {report_folder(rec['id']) / 'report.html'}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
