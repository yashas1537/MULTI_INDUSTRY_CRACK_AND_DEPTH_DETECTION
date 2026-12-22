r"""Before / after picture sheet of SOLAR app reports (original | boxes | depth inside boxes).

Run:  .venv\Scripts\python.exe pipeline\before_after_sheet.py OUT.jpg REPORT_ID [REPORT_ID ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from storage import get_report  # noqa: E402

H = 300


def fit(img):
    s = H / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * s), H), interpolation=cv2.INTER_AREA)


def main():
    out, ids = sys.argv[1], sys.argv[2:]
    rows = []
    for rid in ids:
        rep = get_report(rid)
        f, ai = Path(rep["folder"]), rep["ai"]
        it = ai["items"][0]
        dp = it.get("depth") or {}
        third = dp.get("png") or dp.get("none_png")
        pics = [fit(cv2.imread(str(f / it["original"]))), fit(cv2.imread(str(f / it["overlay"])))]
        if third:
            pics.append(fit(cv2.imread(str(f / third))))
        row = np.hstack([np.hstack([p, np.full((H, 6, 3), 255, np.uint8)]) for p in pics])
        found = ", ".join(f"{c} x{k}" for c, k in ai["overall"]["classes"].items()) or "no defect"
        head = np.full((26, row.shape[1], 3), 35, np.uint8)
        cv2.putText(head, f"{ai['file_name']}  ->  {found}  |  rule severity {ai['overall']['rule_severity']}  |  {rid}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.vstack([head, row]))
    w = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)]) for r in rows]
    top = np.full((30, w, 3), 255, np.uint8)
    cv2.putText(top, "left: before (original)   middle: after (solar1 boxes)   right: Depth Pro distance inside boxes",
                (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(out, np.vstack([top] + rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(out)


if __name__ == "__main__":
    main()
