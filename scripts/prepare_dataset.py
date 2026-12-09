"""Unduh dataset Kaggle, validasi pasangan gambar-anotasi, konversi ke YOLO, bagi train/val/test."""
import argparse, random, shutil, sys, xml.etree.ElementTree as ET
from pathlib import Path
import cv2, yaml

CLASSES = ["pothole", "crack", "manhole"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def norm(name):
    n = str(name).lower()
    if "pothole" in n: return 0
    if "crack" in n: return 1
    if "manhole" in n: return 2
    return None

def download(slug):
    try:
        import kagglehub
        return Path(kagglehub.dataset_download(slug))
    except Exception as e:
        print(f"kagglehub gagal ({e}); mencoba Kaggle CLI...")
        out = Path("data/raw"); out.mkdir(parents=True, exist_ok=True)
        import subprocess
        subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", str(out), "--unzip"], check=True)
        return out

def source_names(root):
    """Cari daftar nama kelas bawaan dataset (data.yaml / classes.txt)."""
    for f in root.rglob("*.yaml"):
        try:
            names = yaml.safe_load(f.read_text()).get("names")
            if isinstance(names, dict): names = [names[k] for k in sorted(names)]
            if names: return list(names)
        except Exception: pass
    for f in root.rglob("classes.txt"):
        return [l.strip() for l in f.read_text().splitlines() if l.strip()]
    return None

def read_labels(path, img_wh, src_names):
    """Kembalikan baris YOLO [(cls,cx,cy,w,h)] dari file .txt (YOLO) atau .xml (VOC)."""
    W, H = img_wh; rows = []
    if path.suffix == ".xml":
        for o in ET.parse(path).getroot().iter("object"):
            c = norm(o.findtext("name", ""))
            b = o.find("bndbox")
            if c is None or b is None: continue
            x1, y1, x2, y2 = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            rows.append((c, (x1+x2)/2/W, (y1+y2)/2/H, (x2-x1)/W, (y2-y1)/H))
    else:
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) < 5: continue
            sid = int(float(p[0]))
            name = src_names[sid] if src_names and sid < len(src_names) else (CLASSES[sid] if sid < 3 else None)
            c = norm(name)
            if c is None: continue
            v = list(map(float, p[1:]))
            if len(v) > 4:  # poligon -> bbox
                xs, ys = v[0::2], v[1::2]
                v = [(min(xs)+max(xs))/2, (min(ys)+max(ys))/2, max(xs)-min(xs), max(ys)-min(ys)]
            rows.append((c, *v[:4]))
    return [r for r in rows if 0 < r[3] <= 1 and 0 < r[4] <= 1 and 0 <= r[1] <= 1 and 0 <= r[2] <= 1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes")
    ap.add_argument("--src", help="Folder dataset lokal (lewati unduhan)")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--split", type=float, nargs=3, default=[0.7, 0.2, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    root = Path(a.src) if a.src else download(a.slug)
    print("Sumber:", root)
    src_names = source_names(root)
    print("Nama kelas sumber:", src_names or "tidak ditemukan (asumsi urutan pothole,crack,manhole)")
    labels = {}
    for f in root.rglob("*"):
        if f.suffix in (".txt", ".xml") and f.name != "classes.txt": labels.setdefault(f.stem, f)
    pairs, skipped = [], 0
    for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT):
        lab = labels.get(img.stem)
        im = cv2.imread(str(img))
        if lab is None or im is None: skipped += 1; continue
        rows = read_labels(lab, (im.shape[1], im.shape[0]), src_names)
        if rows: pairs.append((img, rows))
        else: skipped += 1
    if not pairs: sys.exit("Tidak ada pasangan gambar-anotasi valid. Periksa struktur dataset.")
    random.Random(a.seed).shuffle(pairs)
    n = len(pairs); n_tr = int(n*a.split[0]); n_va = int(n*a.split[1])
    parts = {"train": pairs[:n_tr], "val": pairs[n_tr:n_tr+n_va], "test": pairs[n_tr+n_va:]}
    out = Path(a.out).resolve()
    for s, items in parts.items():
        (out/"images"/s).mkdir(parents=True, exist_ok=True); (out/"labels"/s).mkdir(parents=True, exist_ok=True)
        for img, rows in items:
            shutil.copy(img, out/"images"/s/img.name)
            (out/"labels"/s/f"{img.stem}.txt").write_text(
                "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in rows))
    (out/"data.yaml").write_text(yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": {i: c for i, c in enumerate(CLASSES)}}, sort_keys=False))
    print(f"Selesai: {n} valid, {skipped} dilewati. train/val/test = {[len(v) for v in parts.values()]}")
    print("Konfigurasi:", out/"data.yaml")

if __name__ == "__main__":
    main()
