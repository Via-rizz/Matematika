# Klasifikasi Rambu dengan CNN Ringan (GTSRB) + Dashboard Streamlit

Alur: pilih/unggah citra → resize/normalisasi → filtering (CLAHE+Gaussian) / segmentasi warna (HSV) →
ekstraksi fitur (CNN, feature map) → latih/uji → klasifikasi + Grad-CAM → visualisasi & ekspor laporan.

**Prototipe indikatif, bukan sertifikasi alat.** Detail matematika + skrip video: [MATEMATIKA.md](MATEMATIKA.md)

## Struktur
```
app.py            dashboard Streamlit (5 tab, termasuk tab Matematika)
train.py          latih & evaluasi, simpan ke model/
config.py         subset kelas, ukuran gambar, path
dataset.py        verifikasi label, muat data, split per track, unduh/ekstrak ZIP
preprocess.py     resize, CLAHE, Gaussian, mask HSV, auto-ROI
model_utils.py    CNN, augmentasi, Grad-CAM
MATEMATIKA.md     rumus lengkap + contoh hitung + skrip video
colab_rambu.ipynb notebook Google Colab (langkah demi langkah)
model/            (dibuat oleh train.py; WAJIB ikut di-commit untuk hosting)
```

## Menjalankan di komputer sendiri
```bash
pip install -r requirements.txt
python train.py --download          # unduh GTSRB otomatis (~260 MB) lalu latih
# atau pakai ZIP yang sudah ada:    python train.py --data-dir GTSRB_Final_Training_Images.zip
streamlit run app.py
```
`train.py` menerima: folder dataset, **atau file ZIP langsung** (diekstrak otomatis), atau `--download`.
Hanya *Training Images* yang dibutuhkan (split train/val/test dibuat sendiri, per track).

## Google Colab
Buka `colab_rambu.ipynb` dan jalankan sel dari atas ke bawah. Sel terakhir membuat `model.zip` untuk GitHub.

## Upload ke GitHub dan hosting (Streamlit Community Cloud, gratis)
1. Latih model (Colab/lokal) sampai folder `model/` berisi `model.keras`, `classes.json`, `metrics.json`.
2. Buat repositori baru di GitHub, lalu unggah **seluruh isi folder proyek termasuk `model/`**
   (dataset tidak ikut karena sudah di `.gitignore`):
   ```bash
   git init && git add . && git commit -m "Klasifikasi rambu CNN"
   git branch -M main
   git remote add origin https://github.com/<username>/<repo>.git
   git push -u origin main
   ```
   Tanpa terminal: di GitHub pilih *Add file → Upload files*, seret semua file dan folder `model/`.
3. Buka https://share.streamlit.io → *New app* → pilih repositori, branch `main`, *Main file path* `app.py`.
   Di *Advanced settings* pilih Python 3.11 atau 3.12 → *Deploy*.
4. Tautan publik berbentuk `https://<nama-app>.streamlit.app`.

Catatan hosting: (a) versi TensorFlow saat latih dan saat hosting sebaiknya satu keluarga (cek `tf.__version__`
di Colab); (b) histori pengujian di server bersifat sementara (hilang saat app restart), jadi unduh CSV-nya;
(c) opsi "Contoh dari dataset" tidak tersedia di server karena dataset tidak di-commit, gunakan "Unggah gambar".

## Ganti subset kelas
Edit `SUBSET` di `config.py` (ClassId 0–42), latih ulang.
