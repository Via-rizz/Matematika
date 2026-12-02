"""Verifikasi & pemuatan subset GTSRB (Final_Training/Images)."""
import urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import config, preprocess


def find_root(path):
    p = Path(path)
    for c in [p, p / "Final_Training" / "Images", p / "GTSRB" / "Final_Training" / "Images", p / "Images"]:
        if c.is_dir() and any(d.is_dir() and d.name.isdigit() and len(d.name) == 5 for d in c.iterdir()):
            return c
    return None


def read_csv(folder, cid):
    df = pd.read_csv(folder / f"GT-{cid:05d}.csv", sep=";")
    df.columns = [c.strip().lower() for c in df.columns]   # 'Roi.X1' -> 'roi.x1'
    return df


def verify_dataset(root, subset):
    """Cek tiap kelas di subset: folder, CSV, jumlah gambar, ClassId konsisten."""
    rows, errors = [], []
    for cid in subset:
        folder = root / f"{cid:05d}"
        row = {"ClassId": cid, "Nama": config.ALL_CLASSES.get(cid, "?"),
               "Folder": folder.is_dir(), "CSV": (folder / f"GT-{cid:05d}.csv").is_file(), "Jumlah": 0}
        if not row["Folder"] or not row["CSV"]:
            errors.append(f"Kelas {cid}: folder/CSV tidak ditemukan di {folder}")
        else:
            df = read_csv(folder, cid)
            row["Jumlah"] = len(df)
            if not (df["classid"] == cid).all():
                errors.append(f"Kelas {cid}: ClassId di CSV tidak konsisten")
        rows.append(row)
    return rows, errors


def load_subset(root, subset):
    """Return X (N,32,32,3 uint8 hasil crop ROI + resize), y (indeks 0..K-1), groups (kelas_track)."""
    X, y, groups = [], [], []
    for idx, cid in enumerate(subset):
        folder = root / f"{cid:05d}"
        for r in read_csv(folder, cid).to_dict("records"):
            arr = np.asarray(Image.open(folder / r["filename"]).convert("RGB"))
            crop = arr[r["roi.y1"]:r["roi.y2"] + 1, r["roi.x1"]:r["roi.x2"] + 1]
            X.append(preprocess.resize_raw(crop))
            y.append(idx)
            groups.append(f"{cid}_{int(r['filename'].split('_')[0])}")  # track = 30 foto 1 rambu fisik
    return np.stack(X), np.array(y), np.array(groups)


def split_by_track(y, groups, seed=config.SEED, val=0.15, test=0.15):
    """Split per TRACK (bukan per gambar) supaya foto dari rambu fisik yang sama
    tidak bocor ke train & test (mencegah akurasi terlalu optimis)."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        tracks = np.unique(groups[y == c])
        rng.shuffle(tracks)
        n_te, n_va = max(1, round(test * len(tracks))), max(1, round(val * len(tracks)))
        te_t, va_t = set(tracks[:n_te]), set(tracks[n_te:n_te + n_va])
        for i in np.where(y == c)[0]:
            (te if groups[i] in te_t else va if groups[i] in va_t else tr).append(i)
    return np.array(tr), np.array(va), np.array(te)


GTSRB_URL = ("https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
             "GTSRB_Final_Training_Images.zip")


def prepare(path, download=False):
    """Terima: folder dataset, ATAU file .zip langsung, ATAU folder kosong + download=True.
    ZIP otomatis diekstrak. Return folder 'Images' atau None."""
    p = Path(path)
    if p.suffix.lower() == ".zip":
        zp, out = p, p.parent / "gtsrb_extracted"
    else:
        root = find_root(p)
        if root:
            return root
        zp, out = p / "GTSRB_Final_Training_Images.zip", p
        if not zp.exists() and download:
            out.mkdir(parents=True, exist_ok=True)
            print("Mengunduh GTSRB (~260 MB) ...")
            urllib.request.urlretrieve(GTSRB_URL, zp)
    if not zp.exists():
        return None
    if find_root(out) is None:
        print(f"Mengekstrak {zp.name} ...")
        with zipfile.ZipFile(zp) as z:
            z.extractall(out)
    return find_root(out)
