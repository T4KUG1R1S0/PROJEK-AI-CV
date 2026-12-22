import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "outputs" / "inspections.db"


def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                model_mode TEXT NOT NULL,
                confidence REAL NOT NULL,
                iou REAL NOT NULL,
                pothole_count INTEGER NOT NULL DEFAULT 0,
                crack_count INTEGER NOT NULL DEFAULT 0,
                manhole_count INTEGER NOT NULL DEFAULT 0,
                total INTEGER NOT NULL DEFAULT 0,
                severity_level TEXT NOT NULL,
                severity_score REAL NOT NULL,
                damage_area_pct REAL NOT NULL,
                media_url TEXT,
                detections_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                notes TEXT NOT NULL DEFAULT ''
            )
            """
        )


def save_inspection(rec: dict):
    counts = rec.get("counts", {})
    sev = rec.get("severity", {})
    params = rec.get("params", {})
    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO inspections (
                id, kind, filename, created_at, model_mode, confidence, iou,
                pothole_count, crack_count, manhole_count, total,
                severity_level, severity_score, damage_area_pct,
                media_url, detections_json, status, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec["id"],
                rec["type"],
                rec["filename"],
                rec["created"],
                rec["model_mode"],
                float(params.get("confidence", 0.25)),
                float(params.get("iou", 0.45)),
                int(counts.get("pothole", 0)),
                int(counts.get("crack", 0)),
                int(counts.get("manhole", 0)),
                int(rec.get("total", 0)),
                sev.get("level", "Tidak ada kerusakan"),
                float(sev.get("score", 0.0)),
                float(sev.get("damage_area_pct", 0.0)),
                rec.get("media_url"),
                json.dumps(rec.get("detections", [])),
                rec.get("status", "pending"),
                rec.get("notes", ""),
            ),
        )


def list_inspections(status: str | None = None, severity_level: str | None = None):
    sql = "SELECT * FROM inspections WHERE 1=1"
    args = []
    if status and status != "all":
        sql += " AND status = ?"
        args.append(status)
    if severity_level and severity_level != "all":
        sql += " AND severity_level = ?"
        args.append(severity_level)
    sql += " ORDER BY created_at DESC"
    with get_conn() as conn:
        rows = conn.execute(sql, args).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["detections"] = json.loads(d.pop("detections_json") or "[]")
        items.append(d)
    return items

def get_inspection(item_id: str):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM inspections WHERE id = ?", (item_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["detections"] = json.loads(d.pop("detections_json") or "[]")
    return d


def get_summary():
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_records,
                COALESCE(SUM(pothole_count), 0) AS total_pothole,
                COALESCE(SUM(crack_count), 0) AS total_crack,
                COALESCE(SUM(manhole_count), 0) AS total_manhole,
                COALESCE(SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END), 0) AS pending_count,
                COALESCE(SUM(CASE WHEN status = 'in_progress' THEN 1 ELSE 0 END), 0) AS in_progress_count,
                COALESCE(SUM(CASE WHEN status = 'resolved' THEN 1 ELSE 0 END), 0) AS resolved_count
            FROM inspections
            """
        ).fetchone()
    return dict(row)


def update_inspection(item_id: str, status: str | None = None, notes: str | None = None):
    fields, args = [], []
    if status is not None:
        fields.append("status = ?")
        args.append(status)
    if notes is not None:
        fields.append("notes = ?")
        args.append(notes)
    if not fields:
        return None
    args.append(item_id)
    with get_conn() as conn:
        cur = conn.execute(f"UPDATE inspections SET {', '.join(fields)} WHERE id = ?", args)
        if cur.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM inspections WHERE id = ?", (item_id,)).fetchone()
    d = dict(row)
    d["detections"] = json.loads(d.pop("detections_json") or "[]")
    return d


def delete_inspection(item_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM inspections WHERE id = ?", (item_id,))
        return cur.rowcount > 0
