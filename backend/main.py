"""FastAPI: /health, /detect/image, /detect/video, /history, /export/{id}.{json|csv}, /admin, /api/admin/*."""
import base64
import csv
import io
import json
import os
import subprocess
import time
import uuid
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .db import (
    delete_inspection,
    get_inspection,
    get_summary,
    init_db,
    list_inspections,
    save_inspection,
    update_inspection,
)
from .detector import CLASSES, Detector


def to_h264(path):
    """Ubah mp4v -> H.264 agar bisa diputar di browser."""
    try:
        import imageio_ffmpeg
        out = path.with_suffix(".h264.mp4")
        r = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-i",
                str(path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(out),
            ],
            capture_output=True,
        )
        if r.returncode == 0:
            out.replace(path)
    except Exception as e:
        print("Konversi H.264 dilewati:", e)


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
init_db()

det = Detector(os.getenv("MODEL_PATH", ROOT / "models" / "best.pt"))
app = FastAPI(title="Road Damage Inspector")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
HISTORY = {}  # cache sesi berjalan


class AdminUpdate(BaseModel):
    status: str | None = None
    notes: str | None = None


def store(kind, name, dets, sev, conf, iou, extra, media_url=None):
    rid = uuid.uuid4().hex[:8]
    c = Counter(d["class"] for d in dets)
    rec = {
        "id": rid,
        "type": kind,
        "filename": name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_mode": "demo" if det.demo else "model",
        "params": {"confidence": conf, "iou": iou},
        "counts": {k: c.get(k, 0) for k in CLASSES},
        "total": len(dets),
        "severity": sev,
        "detections": dets,
        "status": "pending",
        "notes": "",
        "media_url": media_url,
        **extra,
    }
    HISTORY[rid] = rec
    save_inspection(rec)
    return rec


@app.get("/health")
def health():
    return det.status()


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...), confidence: float = Form(0.25), iou: float = Form(0.45)):
    frame = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "File bukan gambar yang valid.")
    img, dets, sev = det.detect_image(frame, confidence, iou)
    rec = store("image", file.filename, dets, sev, confidence, iou, {"image_size": [frame.shape[1], frame.shape[0]]})
    cv2.imwrite(str(OUT / f"{rec['id']}.jpg"), img)
    media_url = f"/media/{rec['id']}.jpg"
    rec["media_url"] = media_url
    HISTORY[rec["id"]] = rec
    save_inspection(rec)
    _, buf = cv2.imencode(".jpg", img)
    return {**rec, "annotated_b64": "data:image/jpeg;base64," + base64.b64encode(buf).decode()}


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...), confidence: float = Form(0.25), iou: float = Form(0.45)):
    src = OUT / f"src_{uuid.uuid4().hex[:6]}{Path(file.filename or 'v.mp4').suffix or '.mp4'}"
    src.write_bytes(await file.read())
    tmp = OUT / f"tmp_{uuid.uuid4().hex[:6]}.mp4"
    tracks, sev, meta = det.detect_video(src, tmp, confidence, iou, int(os.getenv("MAX_FRAMES", 900)))
    src.unlink(missing_ok=True)
    to_h264(tmp)
    if meta["frames"] == 0:
        raise HTTPException(400, "Video tidak dapat dibaca.")
    rec = store(
        "video",
        file.filename,
        tracks,
        sev,
        confidence,
        iou,
        {"video": meta, "note": "Deteksi = objek unik hasil tracking."},
    )
    tmp.rename(OUT / f"{rec['id']}.mp4")
    media_url = f"/media/{rec['id']}.mp4"
    rec["media_url"] = media_url
    HISTORY[rec["id"]] = rec
    save_inspection(rec)
    return rec


@app.get("/history")
def history():
    items = list_inspections()
    return [
        {
            "id": r["id"],
            "type": r["kind"],
            "filename": r["filename"],
            "created": r["created_at"],
            "counts": {
                "pothole": r["pothole_count"],
                "crack": r["crack_count"],
                "manhole": r["manhole_count"],
            },
            "total": r["total"],
            "severity": {
                "level": r["severity_level"],
                "score": r["severity_score"],
                "damage_area_pct": r["damage_area_pct"],
            },
            "status": r["status"],
        }
        for r in items
    ]


@app.get("/media/{name}")
def media(name: str):
    p = OUT / Path(name).name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


def get_or_404(rid):
    if rid in HISTORY:
        return HISTORY[rid]
    row = get_inspection(rid)
    if not row:
        raise HTTPException(404, "Laporan tidak ditemukan.")
    rec = {
        "id": row["id"],
        "type": row["kind"],
        "filename": row["filename"],
        "created": row["created_at"],
        "model_mode": row["model_mode"],
        "severity": {
            "level": row["severity_level"],
            "score": row["severity_score"],
            "damage_area_pct": row["damage_area_pct"],
        },
        "counts": {
            "pothole": row["pothole_count"],
            "crack": row["crack_count"],
            "manhole": row["manhole_count"],
        },
        "detections": row["detections"],
        "status": row["status"],
        "notes": row["notes"],
        "media_url": row["media_url"],
    }
    HISTORY[rid] = rec
    return rec


@app.get("/export/{rid}.json")
def export_json(rid: str):
    return Response(
        json.dumps(get_or_404(rid), indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="report_{rid}.json"'},
    )


@app.get("/export/{rid}.csv")
def export_csv(rid: str):
    r = get_or_404(rid)
    s = io.StringIO()
    w = csv.writer(s)
    w.writerow(["report_id", "file", "created", "mode", "severity", "score", "damage_area_pct", *CLASSES])
    w.writerow(
        [
            rid,
            r["filename"],
            r["created"],
            r["model_mode"],
            r["severity"]["level"],
            r["severity"]["score"],
            r["severity"]["damage_area_pct"],
            *r["counts"].values(),
        ]
    )
    w.writerow([])
    w.writerow(["class", "confidence", "track_id", "x1", "y1", "x2", "y2", "area_pct"])
    for d in r["detections"]:
        w.writerow([d["class"], d["confidence"], d.get("track_id") or "", *d["bbox"], d["area_pct"]])
    return Response(
        s.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="report_{rid}.csv"'},
    )


@app.get("/api/admin/summary")
def admin_summary():
    return get_summary()


@app.get("/api/admin/inspections")
def admin_inspections(status: str | None = None, severity_level: str | None = None):
    return {"items": list_inspections(status=status, severity_level=severity_level)}


@app.patch("/api/admin/inspections/{item_id}")
def admin_patch_inspection(item_id: str, payload: AdminUpdate):
    if payload.status and payload.status not in {"pending", "in_progress", "resolved"}:
        raise HTTPException(400, "Status tidak valid.")
    updated = update_inspection(item_id, status=payload.status, notes=payload.notes)
    if not updated:
        raise HTTPException(404, "Data inspeksi tidak ditemukan.")
    if item_id in HISTORY:
        HISTORY[item_id]["status"] = updated["status"]
        HISTORY[item_id]["notes"] = updated["notes"]
    return updated


@app.delete("/api/admin/inspections/{item_id}")
def admin_delete_inspection(item_id: str):
    if not delete_inspection(item_id):
        raise HTTPException(404, "Data inspeksi tidak ditemukan.")
    HISTORY.pop(item_id, None)
    return {"deleted": item_id}


@app.get("/admin")
def admin_page():
    admin_file = ROOT / "frontend" / "admin.html"
    if not admin_file.exists():
        raise HTTPException(404, "frontend/admin.html belum dibuat.")
    return FileResponse(admin_file)


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")
