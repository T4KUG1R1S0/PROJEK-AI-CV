"""Latih YOLOv8, simpan best.pt + metrik per kelas + confusion matrix."""
import argparse, json, shutil
from pathlib import Path
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset/data.yaml")
ap.add_argument("--model", default="yolov8n.pt", help="yolov8n/s/m/l/x.pt")
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--batch_size", type=int, default=16)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--lr0", type=float, default=0.01)
ap.add_argument("--device", default=None, help="0 untuk GPU, cpu untuk CPU")
a = ap.parse_args()

model = YOLO(a.model)
model.train(data=a.data, epochs=a.epochs, batch=a.batch_size, imgsz=a.imgsz, lr0=a.lr0, device=a.device,
            project="runs", name="road_damage", exist_ok=True, patience=20,
            # augmentasi untuk kondisi jalan
            hsv_h=0.015, hsv_s=0.6, hsv_v=0.45,   # kecerahan/kontras/warna
            fliplr=0.5, flipud=0.0, scale=0.5, translate=0.1, degrees=5, mosaic=1.0, close_mosaic=10)

Path("models").mkdir(exist_ok=True)
shutil.copy("runs/road_damage/weights/best.pt", "models/best.pt")
m = YOLO("models/best.pt").val(data=a.data, split="test", plots=True, project="runs", name="eval", exist_ok=True)
names = m.names
rep = {"overall": {"precision": float(m.box.mp), "recall": float(m.box.mr), "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}, "per_class": {}}
for i, c in enumerate(m.box.ap_class_index):
    rep["per_class"][names[int(c)]] = {"precision": float(m.box.p[i]), "recall": float(m.box.r[i]),
                                       "mAP50": float(m.box.ap50[i]), "mAP50-95": float(m.box.ap[i])}
Path("models/metrics.json").write_text(json.dumps(rep, indent=2))
for f in Path("runs/eval").glob("confusion_matrix*.png"): shutil.copy(f, "models/" + f.name)
print(json.dumps(rep, indent=2)); print("Model tersimpan di models/best.pt")
