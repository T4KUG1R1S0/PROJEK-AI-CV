"""Inferensi YOLOv8 + OpenCV, NMS/confidence, area %, tracking video, dan mode demo (fallback)."""
import hashlib, random
from pathlib import Path
import cv2

CLASSES = ["pothole", "crack", "manhole"]
COLORS = {"pothole": (60, 60, 235), "crack": (0, 165, 255), "manhole": (220, 190, 40)}  # BGR
WEIGHT = {"pothole": 3.0, "crack": 1.5, "manhole": 0.0}  # manhole bukan kerusakan

def severity(dets):
    dmg = [d for d in dets if d["class"] != "manhole"]
    area = min(100.0, sum(d["area_pct"] for d in dmg))
    score = area + sum(WEIGHT.get(d["class"], 1.0) for d in dmg)
    level = "Tidak ada kerusakan" if not dmg else "Ringan" if score < 6 else "Sedang" if score < 15 else "Berat"
    return {"level": level, "score": round(score, 2), "damage_area_pct": round(area, 2)}

class Detector:
    def __init__(self, weights):
        self.weights, self.model, self.error = Path(weights), None, None
        if self.weights.exists():
            try:
                from ultralytics import YOLO
                self.model = YOLO(str(self.weights))
            except Exception as e:
                self.error = str(e)

    @property
    def demo(self): return self.model is None

    def status(self):
        return {"status": "ok", "mode": "demo" if self.demo else "model", "weights": str(self.weights),
                "weights_found": self.weights.exists(), "error": self.error,
                "message": "Mode DEMO: best.pt belum ada, hasil deteksi simulasi." if self.demo else "Model terlatih aktif."}

    def _demo(self, shape, seed, conf, shift=0):
        h, w = shape[:2]; r = random.Random(seed); out = []
        for i in range(r.randint(3, 6)):
            c = r.choice(CLASSES); bw, bh = r.uniform(.08, .25) * w, r.uniform(.06, .2) * h
            x, y = r.uniform(0, w - bw), min(r.uniform(.3, .95) * h + shift, h - bh)
            out.append({"class": c, "conf": round(r.uniform(.2, .95), 3), "box": [x, y, x + bw, y + bh], "id": i + 1})
        return [d for d in out if d["conf"] >= conf]

    def _parse(self, res):
        return [{"class": str(self.model.names[int(b.cls)]).lower(), "conf": float(b.conf), "box": b.xyxy[0].tolist(),
                 "id": int(b.id) if b.id is not None else None} for b in res.boxes]

    def _finish(self, raw, shape):
        h, w = shape[:2]; dets = []
        for d in raw:
            x1, y1, x2, y2 = [max(0, v) for v in d["box"]]; x2, y2 = min(x2, w), min(y2, h)
            dets.append({"class": d["class"], "confidence": round(d["conf"], 3), "track_id": d["id"],
                         "bbox": [round(x1), round(y1), round(x2), round(y2)],
                         "area_pct": round((x2 - x1) * (y2 - y1) / (w * h) * 100, 3)})
        return dets

    def annotate(self, frame, dets):
        img = frame.copy()
        for d in dets:
            col = COLORS.get(d["class"], (200, 200, 200)); x1, y1, x2, y2 = d["bbox"]
            tid = f" #{d['track_id']}" if d.get("track_id") else ""
            label = f"{d['class']}{tid} {d['confidence']:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
            cv2.putText(img, label, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def detect_image(self, frame, conf=.25, iou=.45):
        if self.demo:
            raw = self._demo(frame.shape, hashlib.md5(frame.tobytes()[:4096]).hexdigest(), conf)
        else:  # NMS (iou) dan filter confidence dijalankan Ultralytics
            raw = self._parse(self.model.predict(frame, conf=conf, iou=iou, agnostic_nms=True, verbose=False)[0])
        dets = self._finish(raw, frame.shape)
        return self.annotate(frame, dets), dets, severity(dets)

    def detect_video(self, src, dst, conf=.25, iou=.45, max_frames=900):
        cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or 25
        W, H = int(cap.get(3)), int(cap.get(4))
        wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        tracks, peak, n = {}, {"score": -1}, 0
        while n < max_frames:
            ok, f = cap.read()
            if not ok: break
            if self.demo:
                raw = self._demo(f.shape, "video", conf, shift=n * 0.8)
            else:  # ByteTrack: objek yang sama tidak dihitung ganda
                raw = self._parse(self.model.track(f, persist=True, tracker="bytetrack.yaml", conf=conf, iou=iou, verbose=False)[0])
            dets = self._finish(raw, f.shape)
            for d in dets:
                key = d["track_id"] if d["track_id"] is not None else f"{d['class']}-{n}-{d['bbox'][0]//50}"
                t = tracks.setdefault(key, {**d, "frames": 0}); t["frames"] += 1
                if d["confidence"] > t["confidence"]: t.update({k: d[k] for k in ("confidence", "bbox", "area_pct")})
            sev = severity(dets)
            if sev["score"] > peak["score"]: peak = sev
            wr.write(self.annotate(f, dets)); n += 1
        cap.release(); wr.release()
        return list(tracks.values()), peak, {"frames": n, "fps": round(fps, 1), "width": W, "height": H}
