"""Dashboard Streamlit: klasifikasi rambu (CNN ringan).  Jalankan: streamlit run app.py"""
import json, time
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import config, preprocess, dataset, gdrive_data

# =====================================================================
#  >>> ISI LINK GOOGLE DRIVE (ZIP DATASET) DI SINI <<<
#  Contoh: "https://drive.google.com/file/d/XXXXXXXXXXXX/view?usp=sharing"
#  Pastikan berbagi: "Siapa saja yang memiliki link".
# =====================================================================
GDRIVE_URL = "https://drive.google.com/drive/folders/1xwpeDY9MALuJxT2EEjRvrOgMSSzK0n84?usp=sharing"
# =====================================================================

st.set_page_config(page_title="Klasifikasi Rambu - CNN Ringan", layout="wide")
HIST_COLS = ["waktu", "sumber", "file", "prediksi_id", "prediksi_nama", "confidence",
             "label_benar_id", "benar", "tidak_yakin", "lat_pra_ms", "lat_infer_ms", "lat_total_ms"]


def get_gdrive_url():
    """Prioritas: konstanta GDRIVE_URL di atas, lalu st.secrets['GDRIVE_URL'] (opsional)."""
    if GDRIVE_URL.strip():
        return GDRIVE_URL.strip()
    try:
        return str(st.secrets.get("GDRIVE_URL", "")).strip()
    except Exception:
        return ""


# ---------------------------------------------------------------- util
@st.cache_resource
def load_bundle():
    if not (config.MODEL_PATH.exists() and config.CLASSES_PATH.exists()):
        return None
    import tensorflow as tf, model_utils
    model = tf.keras.models.load_model(config.MODEL_PATH)
    model(np.zeros((1, config.IMG_SIZE, config.IMG_SIZE, 3), np.float32), training=False)  # warm-up
    return {"model": model, "grad": model_utils.make_grad_model(model),
            "feat": model_utils.make_feature_model(model), "mu": model_utils,
            "classes": json.load(open(config.CLASSES_PATH))}


def load_metrics():
    return json.load(open(config.METRICS_PATH)) if config.METRICS_PATH.exists() else None


def load_history():
    if config.HISTORY_FILE.exists():
        return pd.read_csv(config.HISTORY_FILE)
    return pd.DataFrame(columns=HIST_COLS)


def plot_cm(cm, labels, normalize=False, title=""):
    cm = np.array(cm, dtype=float)
    if normalize:
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Label sebenarnya"); ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}" if normalize else int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.tight_layout()
    return fig


def heat_overlay(base, cam):
    h = cv2.resize(cam, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    h = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * np.clip(h, 0, 1)), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base, 0.55, h, 0.45, 0)


def run_pipeline(rgb, bundle):
    t0 = time.perf_counter()
    raw, proc, x = preprocess.preprocess(rgb)
    t1 = time.perf_counter()
    probs = bundle["model"](x, training=False).numpy()[0]
    t2 = time.perf_counter()
    return raw, proc, x, probs, (t1 - t0) * 1000, (t2 - t1) * 1000


def get_dataset_root():
    """Cari dataset lokal; jika belum ada dan GDRIVE_URL terisi, unduh otomatis dari Google Drive.
    Mengembalikan (root, pesan_error)."""
    root = dataset.find_root(config.DATA_DIR)
    if root is not None:
        return root, None
    url = get_gdrive_url()
    if not url:
        return None, "no_url"
    if st.session_state.get("gdrive_failed"):
        return None, st.session_state["gdrive_failed"]
    try:
        with st.spinner("Mengunduh dataset dari Google Drive (sekali saja, bisa beberapa menit)..."):
            gdrive_data.ensure_dataset(url, config.DATA_DIR)
        root = dataset.find_root(config.DATA_DIR)
        if root is None:
            raise RuntimeError("Zip terunduh dan diekstrak, tetapi folder kelas (00000, 00001, ...) tidak ditemukan.")
        return root, None
    except Exception as e:
        st.session_state["gdrive_failed"] = str(e)
        return None, str(e)


def build_report(metrics, hist, classes):
    L = ["# Laporan Prototipe Klasifikasi Rambu (CNN Ringan)", f"_Dibuat: {datetime.now():%Y-%m-%d %H:%M}_", "",
         "> **Prototipe indikatif, bukan sertifikasi alat.**", "", "## Kelas yang digunakan"]
    L += [f"- {i}: {n}" for i, n in zip(classes["ids"], classes["names"])]
    if metrics:
        c, lat = metrics["counts"], metrics["latency_ms"]
        L += ["", "## Evaluasi (data uji, split per track)",
              f"- Model: CNN 3 blok konvolusi, {metrics['n_params']:,} parameter, input {metrics['img_size']}x{metrics['img_size']}",
              f"- Data: train {c['train']} / val {c['val']} / test {c['test']}",
              f"- Akurasi uji: {metrics['test_accuracy']:.4f} | Macro-F1: {metrics['macro_f1']:.4f}",
              f"- Latensi inferensi: median {lat['median']:.2f} ms, rerata {lat['mean']:.2f} ms, p95 {lat['p95']:.2f} ms (n={lat['n']})",
              "", "### Uji ketahanan (akurasi)"]
        L += [f"- {k}: {v:.4f}" for k, v in metrics["robustness"].items()]
        L += ["", "### Per kelas (precision / recall / F1)"]
        for n in metrics["class_names"]:
            r = metrics["report"][n]
            L.append(f"- {n}: {r['precision']:.3f} / {r['recall']:.3f} / {r['f1-score']:.3f} (n={int(r['support'])})")
    L += ["", "## Histori pengujian", f"- Jumlah pengujian: {len(hist)}"]
    lab = hist.dropna(subset=["label_benar_id"]) if len(hist) else hist
    if len(lab):
        L.append(f"- Akurasi pada {len(lab)} pengujian berlabel: {lab['benar'].mean():.3f}")
    if len(hist):
        L.append(f"- Latensi total median: {hist['lat_total_ms'].median():.2f} ms")
    L += ["", "## Catatan validitas",
          "- Hanya mengenali subset kelas di atas; gambar di luar subset tetap dipaksa ke salah satu kelas (gunakan ambang confidence).",
          "- Dataset GTSRB: rambu Jerman, sudah ter-crop; belum tentu mewakili rambu Indonesia.",
          "- Split per track untuk mencegah kebocoran data; akurasi tetap tidak menjamin performa lapangan.",
          "- Latensi diukur pada perangkat lokal, tanpa batch; bukan ukuran perangkat tertanam/real-time.",
          "- Auto-ROI berbasis warna bersifat indikatif, bukan detektor rambu (bukan GTSDB).",
          "- Grad-CAM/mask adalah alat bantu interpretasi, bukan bukti kausal.",
          "- Hasil adalah prototipe indikatif, bukan sertifikasi alat."]
    return "\n".join(L)


# ---------------------------------------------------------------- sidebar
bundle, metrics = load_bundle(), load_metrics()
st.title("🚦 Klasifikasi Rambu Lalu Lintas - CNN Ringan")
#st.caption("Prototipe indikatif (bukan sertifikasi alat). Dataset: GTSRB, subset kelas.")
if bundle is None:
    st.error("Model belum ada. Jalankan `python train.py` terlebih dahulu (lihat README).")
    st.stop()
classes = bundle["classes"]
ids, names = classes["ids"], classes["names"]

with st.sidebar:
    st.header("Input")
    src = st.radio("Sumber citra", ["Unggah gambar", "Contoh dari dataset"])
    thr = st.slider("Ambang confidence", 0.30, 0.99, config.CONF_THRESHOLD, 0.01)
    roi_mode = st.radio("ROI (lokasi rambu)", ["Tanpa crop", "Auto-ROI (mask warna, indikatif)", "Crop manual"])
    st.divider()
    st.subheader("Kelas rambu (subset)")
    st.dataframe(pd.DataFrame({"ClassId": ids, "Nama": names}), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- tabs
tab1, tab2, tab3, tab5 = st.tabs(["🔍 Prediksi & Proses", "📊 Evaluasi Model", "🕘 Histori Pengujian", "∑ Matematika"])

with tab1:
    rgb, fname, true_default = None, None, None
    if src == "Unggah gambar":
        up = st.file_uploader("Unggah citra rambu (jpg/png/ppm)", type=["jpg", "jpeg", "png", "ppm", "bmp"])
        if up:
            rgb, fname = np.asarray(Image.open(up).convert("RGB")), up.name
    else:
        root, err = get_dataset_root()
        if root is None:
            if err == "no_url":
                st.info(f"Dataset tidak ditemukan di `{config.DATA_DIR}`. "
                        "Isi `GDRIVE_URL` di bagian atas `app.py` untuk mengunduh dari Google Drive, atau gunakan opsi unggah.")
            else:
                st.error(f"Gagal menyiapkan dataset dari Google Drive: {err}")
                if st.button("🔄 Coba unduh ulang"):
                    st.session_state.pop("gdrive_failed", None)
                    st.rerun()
        else:
            cid = st.selectbox("Kelas", ids, format_func=lambda c: f"{c}: {config.ALL_CLASSES[c]}")
            files = sorted(p for p in (root / f"{cid:05d}").glob("*.ppm"))
            if not files:
                st.warning(f"Tidak ada file .ppm untuk kelas {cid} di `{root}`.")
            else:
                k = st.slider("Indeks gambar", 0, max(len(files) - 1, 1), 0) if len(files) > 1 else 0
                rgb, fname, true_default = np.asarray(Image.open(files[k]).convert("RGB")), files[k].name, cid

    if rgb is not None:
        H, W = rgb.shape[:2]
        box = None
        if roi_mode.startswith("Auto"):
            box = preprocess.auto_roi(rgb)
            if box is None:
                st.warning("Auto-ROI tidak menemukan area berwarna rambu; memakai gambar penuh.")
        elif roi_mode == "Crop manual":
            xr = st.slider("Rentang X (%)", 0, 100, (0, 100)); yr = st.slider("Rentang Y (%)", 0, 100, (0, 100))
            if xr[1] - xr[0] >= 5 and yr[1] - yr[0] >= 5:
                box = (int(W * xr[0] / 100), int(H * yr[0] / 100), int(W * xr[1] / 100), int(H * yr[1] / 100))
        crop = rgb if box is None else rgb[box[1]:box[3], box[0]:box[2]]
        shown = rgb.copy()
        if box:
            cv2.rectangle(shown, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), max(1, W // 150))

        raw, proc, x, probs, t_pre, t_inf = run_pipeline(crop, bundle)
        top = int(probs.argmax()); conf = float(probs[top]); unsure = conf < thr
        st.session_state["last"] = {"probs": probs, "top": top}
        up_sz = lambda im, m=cv2.INTER_NEAREST: cv2.resize(im, (192, 192), interpolation=m)
        disp = up_sz(proc, cv2.INTER_CUBIC)
        mask = preprocess.hsv_mask(disp)
        t = time.perf_counter(); cam = bundle["mu"].gradcam(bundle["grad"], x, top); t_cam = (time.perf_counter() - t) * 1000

        st.subheader("Citra asli vs proses")
        c = st.columns(3)
        c[0].image(shown, caption=f"1. Asli {W}x{H}" + (" + ROI" if box else ""), use_container_width=True)
        c[1].image(up_sz(raw), caption=f"2. Resize {config.IMG_SIZE}x{config.IMG_SIZE} (diperbesar)", use_container_width=True)
        c[2].image(disp, caption="3. Filtering (CLAHE + Gaussian)", use_container_width=True)
        c = st.columns(3)
        c[0].image(mask, caption="4. Mask warna merah/biru (segmentasi)", use_container_width=True)
        c[1].image(preprocess.mask_overlay(disp, mask), caption="5. Overlay mask", use_container_width=True)
        c[2].image(heat_overlay(disp, cam), caption=f"6. Heatmap Grad-CAM (kelas {ids[top]})", use_container_width=True)

        with st.expander("Ekstraksi fitur: feature map konvolusi-1 (8 kanal pertama)"):
            fm = bundle["feat"](x, training=False).numpy()[0]
            cols = st.columns(8)
            for i in range(8):
                f = fm[..., i]; f = (255 * (f - f.min()) / (f.max() - f.min() + 1e-8)).astype(np.uint8)
                cols[i].image(up_sz(f), caption=f"k{i}", use_container_width=True)

        st.subheader("Hasil prediksi")
        a, b = st.columns([1, 1])
        with a:
            st.metric("Prediksi", f"{ids[top]}: {names[top]}")
            st.metric("Confidence", f"{conf:.1%}")
            if unsure:
                st.warning(f"Confidence < {thr:.0%}: hasil ditandai **tidak yakin** (mungkin di luar subset kelas).")
            m = st.columns(3)
            m[0].metric("Pra-proses", f"{t_pre:.1f} ms"); m[1].metric("Inferensi", f"{t_inf:.1f} ms")
            m[2].metric("Total klasifikasi", f"{t_pre + t_inf:.1f} ms")
            st.caption(f"Grad-CAM ({t_cam:.1f} ms) tidak dihitung dalam latensi klasifikasi.")
        with b:
            st.bar_chart(pd.Series(probs, index=[f"{i}: {n}" for i, n in zip(ids, names)]))

        opts = [None] + ids
        gt_i = 0 if true_default is None else opts.index(true_default)
        gt = st.selectbox("Label sebenarnya (opsional, untuk histori)", opts, index=gt_i, key=f"gt_{fname}_{src}",
                          format_func=lambda c: "(tidak diketahui)" if c is None else f"{c}: {config.ALL_CLASSES[c]}")
        if st.button("💾 Simpan ke histori"):
            row = {"waktu": datetime.now().isoformat(timespec="seconds"), "sumber": src, "file": fname,
                   "prediksi_id": ids[top], "prediksi_nama": names[top], "confidence": round(conf, 4),
                   "label_benar_id": gt, "benar": (None if gt is None else bool(gt == ids[top])),
                   "tidak_yakin": bool(unsure), "lat_pra_ms": round(t_pre, 2), "lat_infer_ms": round(t_inf, 2),
                   "lat_total_ms": round(t_pre + t_inf, 2)}
            config.HISTORY_FILE.parent.mkdir(exist_ok=True)
            pd.concat([load_history(), pd.DataFrame([row])]).to_csv(config.HISTORY_FILE, index=False)
            st.success("Tersimpan.")

with tab2:
    if not metrics:
        st.info("metrics.json tidak ditemukan.")
    else:
        c = metrics["counts"]; lat = metrics["latency_ms"]
        m = st.columns(5)
        m[0].metric("Akurasi uji", f"{metrics['test_accuracy']:.2%}"); m[1].metric("Macro-F1", f"{metrics['macro_f1']:.3f}")
        m[2].metric("Parameter", f"{metrics['n_params']:,}"); m[3].metric("Latensi median", f"{lat['median']:.2f} ms")
        m[4].metric("Latensi p95", f"{lat['p95']:.2f} ms")
        st.caption(f"Train {c['train']} / Val {c['val']} / Test {c['test']} - split per track - dilatih {metrics['trained_at']}")
        a, b = st.columns(2)
        with a:
            norm = st.toggle("Normalisasi per baris", value=False)
            st.pyplot(plot_cm(metrics["confusion_matrix"], ids, norm, "Confusion matrix (data uji)"))
        with b:
            st.markdown("**Laporan per kelas**")
            rep = pd.DataFrame(metrics["report"]).T.loc[metrics["class_names"] + ["macro avg", "weighted avg"]]
            st.dataframe(rep.round(3), use_container_width=True)
            st.markdown("**Uji ketahanan (akurasi uji)**")
            st.dataframe(pd.DataFrame({"kondisi": list(metrics["robustness"]),
                                       "akurasi": [round(v, 4) for v in metrics["robustness"].values()]}), hide_index=True)
        h = metrics["history"]
        st.markdown("**Kurva pelatihan**")
        d1, d2 = st.columns(2)
        d1.line_chart(pd.DataFrame({"train": h["loss"], "val": h["val_loss"]}))
        d2.line_chart(pd.DataFrame({"train": h["accuracy"], "val": h["val_accuracy"]}))
        with st.expander("Verifikasi label/kelas dataset"):
            st.dataframe(pd.DataFrame(metrics["dataset_check"]), hide_index=True)

with tab3:
    hist = load_history()
    if hist.empty:
        st.info("Belum ada histori. Simpan hasil dari tab Prediksi.")
    else:
        st.dataframe(hist, use_container_width=True)
        lab = hist.dropna(subset=["label_benar_id"])
        m = st.columns(4)
        m[0].metric("Jumlah pengujian", len(hist)); m[1].metric("Latensi total median", f"{hist['lat_total_ms'].median():.1f} ms")
        m[2].metric("Ditandai tidak yakin", int(hist["tidak_yakin"].sum()))
        m[3].metric("Akurasi (berlabel)", f"{lab['benar'].astype(bool).mean():.1%}" if len(lab) else "-")
        if len(lab):
            cm = pd.crosstab(lab["label_benar_id"].astype(int), lab["prediksi_id"].astype(int)).reindex(index=ids, columns=ids, fill_value=0)
            st.pyplot(plot_cm(cm.values, ids, False, "Confusion matrix histori (berlabel)"))
        st.download_button("⬇️ Unduh histori (CSV)", hist.to_csv(index=False), "histori_pengujian.csv", "text/csv")
        if st.button("🗑️ Hapus histori"):
            config.HISTORY_FILE.unlink(missing_ok=True); st.rerun()

# with tab4:
#     report = build_report(metrics, load_history(), classes)
#     st.markdown(report)
#     st.download_button("⬇️ Ekspor laporan (Markdown)", report, "laporan_rambu.md", "text/markdown")


with tab5:
    st.header("Landasan matematika program")
    # st.caption("Uraian lengkap, contoh hitung manual, dan skrip video: lihat MATEMATIKA.md di repositori.")
    S = [
        ("1. Resize (area averaging) & normalisasi",
         [r"I'(i,j)=\frac{1}{|A_{ij}|}\sum_{(u,v)\in A_{ij}} I(u,v)", r"\tilde I=\frac{I}{255}\in[0,1]"]),
        ("2. CLAHE pada kanal L (LAB)",
         [r"E=\sum_j \max(h(j)-\beta,0),\quad h'(j)=\min(h(j),\beta)+\frac{E}{L}",
          r"T(k)=\mathrm{round}\!\left(\frac{L-1}{N}\sum_{j=0}^{k}h'(j)\right)"]),
        ("3. Filtering Gaussian = konvolusi diskrit",
         [r"(I*K)(i,j)=\sum_{u}\sum_{v}K(u,v)\,I(i-u,\,j-v)", r"G(x,y)=\frac{1}{2\pi\sigma^2}e^{-\frac{x^2+y^2}{2\sigma^2}}"]),
        ("4. Segmentasi warna HSV + morfologi",
         [r"M(i,j)=\mathbb{1}\left[H\in[h_1,h_2]\wedge S\ge s_0\wedge V\ge v_0\right]",
          r"\text{opening: }(M\ominus B)\oplus B,\quad (M\ominus B)(x)=\min_{b\in B}M(x+b)"]),
        ("5. Lapisan konvolusi + ReLU",
         [r"z_{i,j,k}=b_k+\sum_{c}\sum_{u,v}W_{u,v,c,k}\,x_{i+u,\,j+v,\,c}", r"a=\max(0,z)"]),
        ("6. Batch normalization",
         [r"\hat z=\frac{z-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y=\gamma\hat z+\beta"]),
        ("7. Max-pool, Global Average Pooling, Dropout",
         [r"p_{i,j}=\max_{(u,v)\in 2\times2}a_{2i+u,2j+v}", r"g_k=\frac{1}{HW}\sum_{i,j}a_{i,j,k},\qquad \tilde g=\frac{m\odot g}{1-p},\; m\sim\mathrm{Bernoulli}(1-p)"]),
        ("8. Dense + softmax",
         [r"s=Wg+b,\qquad p_c=\frac{e^{s_c-\max_j s_j}}{\sum_j e^{s_j-\max_j s_j}}"]),
        ("9. Loss (cross-entropy berbobot) & gradiennya",
         [r"\mathcal{L}=-\frac1N\sum_n w_{y_n}\ln p_{n,y_n},\quad w_c=\frac{N}{K\,N_c}", r"\frac{\partial\mathcal L}{\partial s_k}=p_k-y_k"]),
        ("10. Optimizer Adam",
         [r"m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2",
          r"\theta_t=\theta_{t-1}-\eta\,\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}"]),
        ("11. Metrik evaluasi",
         [r"P_c=\frac{C_{cc}}{\sum_i C_{ic}},\quad R_c=\frac{C_{cc}}{\sum_j C_{cj}},\quad F1_c=\frac{2P_cR_c}{P_c+R_c},\quad \text{macro-F1}=\frac1K\sum_c F1_c"]),
        ("12. Keputusan dengan ambang & Grad-CAM",
         [r"\hat c=\arg\max_c p_c,\quad \text{tidak yakin jika } \max_c p_c<\tau",
          r"\alpha_k^c=\frac1Z\sum_{i,j}\frac{\partial y^c}{\partial A^k_{i,j}},\qquad L^c=\mathrm{ReLU}\Big(\sum_k\alpha_k^cA^k\Big)"]),
    ]
    for title, eqs in S:
        st.markdown(f"**{title}**")
        for e in eqs:
            st.latex(e)

    st.subheader("Angka nyata dari program")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("Kernel filtering 3x3 yang dipakai OpenCV (binomial, mendekati Gaussian):")
        kg = cv2.getGaussianKernel(3, 0)
        st.dataframe(pd.DataFrame(kg @ kg.T).round(4), hide_index=True)
    with c2:
        rows = []
        for l in bundle["model"].layers:
            try:
                shp = tuple(l.output.shape[1:])
            except Exception:
                shp = ""
            macs = ""
            if l.__class__.__name__ == "Conv2D":
                kh, kw, cin, cout = l.kernel.shape
                macs = int(shp[0] * shp[1] * cout * kh * kw * cin)
            elif l.__class__.__name__ == "Dense":
                macs = int(l.kernel.shape[0] * l.kernel.shape[1])
            rows.append({"layer": l.name, "keluaran": str(shp), "parameter": l.count_params(), "MAC": macs})
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True)
        st.caption(f"Total parameter {int(df['parameter'].sum()):,}; total MAC {int(pd.to_numeric(df['MAC'], errors='coerce').sum()):,} per citra.")
    last = st.session_state.get("last")
    if last:
        p = np.clip(last["probs"], 1e-12, 1)
        st.markdown("**Softmax pada citra terakhir yang diuji**")
        st.dataframe(pd.DataFrame({"kelas": ids, "p": p.round(4), "-ln p": (-np.log(p)).round(3)}), hide_index=True)
        st.write(f"Σp = {p.sum():.4f}   |   entropi H = -Σ p ln p = {-(p*np.log(p)).sum():.3f} nat   |   "
                 f"loss jika kelas benar = prediksi: {-np.log(p[last['top']]):.3f}")
    else:
        st.info("Uji satu gambar di tab Prediksi untuk melihat perhitungan softmax nyata di sini.")
