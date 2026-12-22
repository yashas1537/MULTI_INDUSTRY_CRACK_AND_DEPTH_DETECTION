"""SQLite + file storage for uploads, AI results, reports and human reviews.

Everything lives in the data folder from app/config.json (default app_data inside this project folder;
a relative path is taken relative to the project folder, so the whole folder can be moved):
  concrete_crack_app.db         - database (reports + reviews tables)
  reports/<report id>/          - upload copy, images, video, ai_record.json, report.html, report.pdf
"""
import json
import secrets
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
CONFIG = json.loads((APP_DIR / "config.json").read_text(encoding="utf-8"))

STATUS_PENDING = "PENDING HUMAN VERIFICATION"
STATUS_VERIFIED = "VERIFIED"
STATUS_REJECTED = "REJECTED"
STATUS_REINSPECT = "NEEDS RE-INSPECTION"
DECISION_TO_STATUS = {"APPROVE": STATUS_VERIFIED, "REJECT": STATUS_REJECTED,
                      "NEEDS RE-INSPECTION": STATUS_REINSPECT}
ALL_STATUSES = [STATUS_PENDING, STATUS_VERIFIED, STATUS_REJECTED, STATUS_REINSPECT]


def data_dir():
    d = Path(CONFIG["data_dir"])
    if not d.is_absolute():
        d = ROOT / d
    if d.drive and not Path(d.drive + "\\").exists():          # e.g. D: missing on another computer
        d = ROOT / CONFIG.get("data_dir_fallback", "app_data")
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:                                             # drive exists but cannot be written (DVD, card reader)
        d = ROOT / CONFIG.get("data_dir_fallback", "app_data")
        d.mkdir(parents=True, exist_ok=True)
    (d / "reports").mkdir(exist_ok=True)
    return d


DATA = data_dir()
DB = DATA / "concrete_crack_app.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    file_name TEXT NOT NULL,
    media_type TEXT NOT NULL,              -- image | video
    crack_count INTEGER NOT NULL,
    rule_severity TEXT,
    ai_severity TEXT,
    final_severity TEXT,
    status TEXT NOT NULL,
    reviewer TEXT,
    reviewer_role TEXT,
    reviewed_at TEXT,
    folder TEXT NOT NULL,
    ai_json TEXT NOT NULL,                 -- original AI version (never changed after creation)
    human_json TEXT                        -- latest human-edited version
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id TEXT NOT NULL REFERENCES reports(id),
    created_at TEXT NOT NULL,
    reviewer_name TEXT NOT NULL,
    reviewer_role TEXT NOT NULL,
    decision TEXT NOT NULL,
    final_severity TEXT,
    section_ratings TEXT,
    edited_json TEXT,
    comments TEXT
);
CREATE INDEX IF NOT EXISTS idx_reports_created ON reports(created_at);
CREATE INDEX IF NOT EXISTS idx_reviews_report ON reviews(report_id);
"""


def connect():
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    return con


with closing(connect()) as _c:
    _c.executescript(SCHEMA)
    _c.commit()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def new_report_id():
    return f"SCR-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2).upper()}"


def report_folder(report_id):
    f = DATA / "reports" / report_id
    f.mkdir(parents=True, exist_ok=True)
    return f


def save_new_report(record):
    """Insert a freshly analysed report (status PENDING). record = AI version dict."""
    folder = report_folder(record["id"])
    (folder / "ai_record.json").write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str),
                                           encoding="utf-8")
    with closing(connect()) as con:
        con.execute("""INSERT INTO reports (id, created_at, file_name, media_type, crack_count, rule_severity,
                       ai_severity, final_severity, status, folder, ai_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (record["id"], record["created_at"], record["file_name"], record["media_type"],
                     record["overall"]["crack_count"], record["overall"]["rule_severity"],
                     record["overall"]["ai_severity"], None, STATUS_PENDING, f"reports/{record['id']}",
                     json.dumps(record, ensure_ascii=False, default=str)))
        con.commit()


def save_review(report_id, reviewer_name, reviewer_role, decision, final_severity, ratings, edited, comments):
    status = DECISION_TO_STATUS[decision]
    ts = now()
    human = {**edited, "final_severity": final_severity, "section_ratings": ratings, "comments": comments,
             "reviewer_name": reviewer_name, "reviewer_role": reviewer_role, "decision": decision,
             "status": status, "reviewed_at": ts}
    with closing(connect()) as con:
        con.execute("""INSERT INTO reviews (report_id, created_at, reviewer_name, reviewer_role, decision,
                       final_severity, section_ratings, edited_json, comments) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (report_id, ts, reviewer_name, reviewer_role, decision, final_severity,
                     json.dumps(ratings), json.dumps(edited, ensure_ascii=False), comments))
        con.execute("""UPDATE reports SET status=?, final_severity=?, reviewer=?, reviewer_role=?, reviewed_at=?,
                       human_json=? WHERE id=?""",
                    (status, final_severity, reviewer_name, reviewer_role, ts,
                     json.dumps(human, ensure_ascii=False), report_id))
        con.commit()
    (report_folder(report_id) / "human_record.json").write_text(json.dumps(human, indent=2, ensure_ascii=False),
                                                                 encoding="utf-8")
    return human


def get_report(report_id):
    with closing(connect()) as con:
        row = con.execute("SELECT * FROM reports WHERE id=?", (report_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["folder"] = str(DATA / "reports" / d["id"])   # always the CURRENT data folder (the stored path may be old)
    d["ai"] = json.loads(d.pop("ai_json"))
    hj = d.pop("human_json")
    d["human"] = json.loads(hj) if hj else None
    return d


def get_reviews(report_id):
    with closing(connect()) as con:
        rows = con.execute("SELECT * FROM reviews WHERE report_id=? ORDER BY id", (report_id,)).fetchall()
    return [dict(r) for r in rows]


def list_reports(search="", status="All", severity="All", date_from="", date_to=""):
    q, args = "SELECT * FROM reports WHERE 1=1", []
    if search:
        q += " AND (id LIKE ? OR file_name LIKE ? OR IFNULL(reviewer,'') LIKE ?)"
        args += [f"%{search}%"] * 3
    if status and status != "All":
        q += " AND status=?"
        args.append(status)
    if severity and severity != "All":
        q += " AND COALESCE(final_severity, rule_severity)=?"
        args.append(severity)
    if date_from:
        q += " AND created_at >= ?"
        args.append(date_from.strip())
    if date_to:
        q += " AND created_at <= ?"
        args.append(date_to.strip() + " 23:59:59")
    q += " ORDER BY created_at DESC"
    with closing(connect()) as con:
        rows = con.execute(q, args).fetchall()
    return [{**{k: r[k] for k in r.keys() if k not in ("ai_json", "human_json")},
             "folder": str(DATA / "reports" / r["id"])} for r in rows]


def stats():
    with closing(connect()) as con:
        total = con.execute("SELECT COUNT(*), COALESCE(SUM(crack_count),0) FROM reports").fetchone()
        by_status = dict(con.execute("SELECT status, COUNT(*) FROM reports GROUP BY status").fetchall())
        by_sev = dict(con.execute(
            "SELECT COALESCE(final_severity, rule_severity), COUNT(*) FROM reports GROUP BY 1").fetchall())
        by_media = dict(con.execute("SELECT media_type, COUNT(*) FROM reports GROUP BY 1").fetchall())
    return {"total": total[0], "cracks": total[1], "by_status": by_status, "by_severity": by_sev,
            "by_media": by_media}


def disk_free_gb(path):
    try:
        return round(shutil.disk_usage(path).free / 2**30, 2)
    except OSError:
        return None
