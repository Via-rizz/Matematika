"""Konfigurasi terpusat. Ubah SUBSET untuk memilih kelas rambu yang dipakai."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
# Bisa diubah lewat variabel lingkungan RAMBU_DATA_DIR (dipakai di Colab)
DATA_DIR = Path(os.environ.get("RAMBU_DATA_DIR", BASE_DIR / "data" / "GTSRB" / "Final_Training" / "Images"))
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.keras"
CLASSES_PATH = MODEL_DIR / "classes.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
HISTORY_FILE = BASE_DIR / "history" / "history.csv"

IMG_SIZE = 32          # input CNN 32x32 (ringan)
SEED = 42
CONF_THRESHOLD = 0.70  # di bawah ini ditandai "tidak yakin"

# 43 kelas resmi GTSRB (ClassId -> nama)
ALL_CLASSES = {
    0: "Batas kecepatan 20", 1: "Batas kecepatan 30", 2: "Batas kecepatan 50",
    3: "Batas kecepatan 60", 4: "Batas kecepatan 70", 5: "Batas kecepatan 80",
    6: "Akhir batas kecepatan 80", 7: "Batas kecepatan 100", 8: "Batas kecepatan 120",
    9: "Dilarang menyalip", 10: "Dilarang menyalip (>3,5 t)",
    11: "Hak jalan di persimpangan", 12: "Jalan utama (prioritas)", 13: "Beri jalan (Yield)",
    14: "Berhenti (Stop)", 15: "Dilarang untuk kendaraan", 16: "Dilarang kendaraan >3,5 t",
    17: "Dilarang masuk", 18: "Hati-hati umum", 19: "Tikungan berbahaya kiri",
    20: "Tikungan berbahaya kanan", 21: "Tikungan ganda", 22: "Jalan bergelombang",
    23: "Jalan licin", 24: "Jalan menyempit (kanan)", 25: "Pekerjaan jalan",
    26: "Lampu lalu lintas", 27: "Pejalan kaki", 28: "Anak-anak menyeberang",
    29: "Sepeda menyeberang", 30: "Waspada es/salju", 31: "Satwa liar menyeberang",
    32: "Akhir semua batasan", 33: "Belok kanan", 34: "Belok kiri", 35: "Lurus saja",
    36: "Lurus atau kanan", 37: "Lurus atau kiri", 38: "Tetap kanan", 39: "Tetap kiri",
    40: "Bundaran wajib", 41: "Akhir larangan menyalip", 42: "Akhir larangan menyalip (>3,5 t)",
}

# Subset kelas yang dilatih (8 kelas): sengaja memuat 2 kelas yang mirip
# (batas 30 vs 50) agar evaluasi lebih informatif.
SUBSET = [1, 2, 12, 13, 14, 17, 33, 34]
