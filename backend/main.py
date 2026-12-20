"""FastAPI: /health, /detect/image, /detect/video, /history, /export/{id}.{json|csv}."""
import base64, csv, io, json, os, time, uuid
from collections import Counter
from pathlib import Path
import cv2, numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from .detector import CLASSES, Detector

import subprocess

def to_h264(path):
    """Ubah mp4v -> H.264 agar bisa diputar di browser."""
    try:
        import imageio_ffmpeg
        out = path.with_suffix(".h264.mp4")
        r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(path), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out)], capture_output=True)
        if r.returncode == 0:
            out.replace(path)
    except Exception as e:
        print("Konversi H.264 dilewati:", e)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
det = Detector(os.getenv("MODEL_PATH", ROOT / "models" / "best.pt"))
app = FastAPI(title="Road Damage Inspector")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
HISTORY = {}  # sesi berjalan (in-memory)

def store(kind, name, dets, sev, conf, iou, extra):
    rid = uuid.uuid4().hex[:8]; c = Counter(d["class"] for d in dets)
    rec = {"id": rid, "type": kind, "filename": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "model_mode": "demo" if det.demo else "model", "params": {"confidence": conf, "iou": iou},
           "counts": {k: c.get(k, 0) for k in CLASSES}, "total": len(dets), "severity": sev, "detections": dets, **extra}
    HISTORY[rid] = rec
    return rec

@app.get("/health")
def health(): return det.status()

@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...), confidence: float = Form(.25), iou: float = Form(.45)):
    frame = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None: raise HTTPException(400, "File bukan gambar yang valid.")
    img, dets, sev = det.detect_image(frame, confidence, iou)
    rec = store("image", file.filename, dets, sev, confidence, iou, {"image_size": [frame.shape[1], frame.shape[0]]})
    cv2.imwrite(str(OUT / f"{rec['id']}.jpg"), img)
    rec["media_url"] = f"/media/{rec['id']}.jpg"
    _, buf = cv2.imencode(".jpg", img)
    return {**rec, "annotated_b64": "data:image/jpeg;base64," + base64.b64encode(buf).decode()}

@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...), confidence: float = Form(.25), iou: float = Form(.45)):
    src = OUT / f"src_{uuid.uuid4().hex[:6]}{Path(file.filename or 'v.mp4').suffix or '.mp4'}"
    src.write_bytes(await file.read()); tmp = OUT / f"tmp_{uuid.uuid4().hex[:6]}.mp4"
    tracks, sev, meta = det.detect_video(src, tmp, confidence, iou, int(os.getenv("MAX_FRAMES", 900)))
    src.unlink(missing_ok=True)
    to_h264(tmp)
    if meta["frames"] == 0: raise HTTPException(400, "Video tidak dapat dibaca.")
    rec = store("video", file.filename, tracks, sev, confidence, iou, {"video": meta, "note": "Deteksi = objek unik hasil tracking."})
    tmp.rename(OUT / f"{rec['id']}.mp4"); rec["media_url"] = f"/media/{rec['id']}.mp4"
    return rec

@app.get("/history")
def history(): return [{k: r[k] for k in ("id", "type", "filename", "created", "counts", "total", "severity")} for r in reversed(list(HISTORY.values()))]

@app.get("/media/{name}")
def media(name: str):
    p = OUT / Path(name).name
    if not p.exists(): raise HTTPException(404)
    return FileResponse(p)

def get_or_404(rid):
    if rid not in HISTORY: raise HTTPException(404, "Laporan tidak ditemukan.")
    return HISTORY[rid]

@app.get("/export/{rid}.json")
def export_json(rid: str):
    return Response(json.dumps(get_or_404(rid), indent=2), media_type="application/json", headers={"Content-Disposition": f'attachment; filename="report_{rid}.json"'})

@app.get("/export/{rid}.csv")
def export_csv(rid: str):
    r = get_or_404(rid); s = io.StringIO(); w = csv.writer(s)
    w.writerow(["report_id", "file", "created", "mode", "severity", "score", "damage_area_pct", *CLASSES])
    w.writerow([rid, r["filename"], r["created"], r["model_mode"], r["severity"]["level"], r["severity"]["score"], r["severity"]["damage_area_pct"], *r["counts"].values()])
    w.writerow([]); w.writerow(["class", "confidence", "track_id", "x1", "y1", "x2", "y2", "area_pct"])
    for d in r["detections"]: w.writerow([d["class"], d["confidence"], d.get("track_id") or "", *d["bbox"], d["area_pct"]])
    return Response(s.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="report_{rid}.csv"'})

@app.get("/")
def index(): return FileResponse(ROOT / "frontend" / "index.html")
