# Road Damage Inspector

Deteksi, analisis, dan inspeksi kerusakan jalan (`pothole`, `crack`, `manhole`) dengan YOLOv8 + OpenCV, FastAPI, dan UI web.

## Struktur
```
scripts/prepare_dataset.py   unduh, validasi, konversi YOLO, split train/val/test
scripts/train.py             latih YOLOv8, simpan models/best.pt + metrik + confusion matrix
backend/detector.py          inferensi, NMS, luas area, ByteTrack, severity, mode demo
backend/main.py              API FastAPI (juga menyajikan frontend/index.html)
frontend/index.html          UI drag-and-drop (tanpa build step)
models/                      letakkan best.pt di sini
```

## 1. Instalasi
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Menyiapkan dataset Kaggle
Buat API token di Kaggle (Settings → API → Create New Token), simpan sebagai `~/.kaggle/kaggle.json` (atau set `KAGGLE_USERNAME` dan `KAGGLE_KEY`).
```bash
python scripts/prepare_dataset.py
# atau dari folder lokal hasil unduhan manual:
python scripts/prepare_dataset.py --src /path/ke/dataset
```
Skrip membaca anotasi YOLO (.txt) maupun Pascal VOC (.xml), mencocokkan nama kelas ke `pothole/crack/manhole`, membuang pasangan tidak valid, dan menulis `dataset/data.yaml` (split 70/20/10, ubah dengan `--split`). Periksa log "Nama kelas sumber" untuk memastikan pemetaan benar.

## 3. Training
```bash
python scripts/train.py --epochs 50 --batch_size 16 --imgsz 640 --lr0 0.01 --model yolov8n.pt --device 0
```
Augmentasi: HSV (kecerahan/kontras), flip horizontal, skala, translasi, rotasi kecil, mosaic. Hasil: `models/best.pt`, `models/metrics.json` (Precision, Recall, mAP@50, mAP@50-95 total dan per kelas), `models/confusion_matrix*.png`.

### Google Colab
1. Runtime → Change runtime type → GPU. Unggah folder proyek (atau `git clone`).
2. Jalankan:
```python
!pip install -r requirements.txt
import os; os.environ["KAGGLE_USERNAME"]="..."; os.environ["KAGGLE_KEY"]="..."
!python scripts/prepare_dataset.py
!python scripts/train.py --epochs 50 --device 0
from google.colab import files; files.download("models/best.pt")
```
3. Salin `best.pt` ke folder `models/` di mesin lokal.

## 4. Menjalankan aplikasi
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Buka http://localhost:8000. Docs API: `/docs`.

Tanpa `models/best.pt`, aplikasi berjalan dalam **mode demo** (lencana kuning di UI; deteksi simulasi) sehingga seluruh alur dapat diuji. Variabel opsional: `MODEL_PATH`, `MAX_FRAMES` (default 900 frame per video).

## API
| Endpoint | Fungsi |
|---|---|
| `GET /health` | status model/mode |
| `POST /detect/image` | form: `file`, `confidence`, `iou` |
| `POST /detect/video` | sama; tracking ByteTrack, hitungan = objek unik |
| `GET /history` | riwayat sesi |
| `GET /export/{id}.json`, `/export/{id}.csv` | laporan; media anotasi di `/media/{id}.jpg|mp4` |

## Catatan severity
`skor = total luas bbox kerusakan (% frame) + 3×pothole + 1.5×crack`; Ringan < 6, Sedang < 15, Berat ≥ 15. Manhole dihitung terpisah, bukan kerusakan. Ubah bobot di `backend/detector.py`. Video hasil memakai codec `mp4v` (jika tidak diputar di browser, unduh lalu buka dengan pemutar lokal).
