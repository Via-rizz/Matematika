# Landasan Matematika: Klasifikasi Rambu dengan CNN Ringan

Dokumen ini menjelaskan **setiap fungsi matematika** yang dipakai program, urutannya mengikuti alur
*citra → pra-proses → CNN → pelatihan → evaluasi → interpretasi*. Bagian 7 adalah **skrip video** (±10 menit).

**Notasi:** citra $I\in\{0,\dots,255\}^{H\times W\times 3}$; $K=8$ kelas; $N$ jumlah data latih; $N_c$ jumlah data kelas $c$; $\mathbb{1}[\cdot]$ fungsi indikator.

## 0. Alur dan bentuk tensor

| Tahap | Bentuk keluaran | File / fungsi |
|---|---|---|
| Citra asli | $H\times W\times 3$ (15–250 px) | `app.py` |
| Resize + CLAHE + blur | $32\times32\times3$ | `preprocess.py` |
| conv1 (16 filter) + BN | $32\times32\times16$ | `model_utils.build_model` |
| MaxPool 2×2 | $16\times16\times16$ | |
| conv2 (32 filter) + BN → MaxPool | $16\times16\times32 \to 8\times8\times32$ | |
| conv3 (64 filter, `last_conv`) + BN | $8\times8\times64$ | |
| Global Average Pooling | $64$ | |
| Dense + softmax | $K=8$ peluang | |

---

## 1. Pra-proses citra

### 1.1 Resize (area averaging, `cv2.INTER_AREA`)
Setiap piksel keluaran adalah rata-rata piksel sumber dalam jendela $A_{ij}$ yang dicakupnya:

$$I'(i,j)=\frac{1}{\lvert A_{ij}\rvert}\sum_{(u,v)\in A_{ij}} I(u,v)$$

Rata-rata bertindak sebagai *low-pass filter* sehingga mengurangi *aliasing* saat citra diperkecil.

### 1.2 Normalisasi
$$\tilde I(i,j)=\frac{I'(i,j)}{255}\in[0,1]$$
Skala kecil membuat gradien stabil dan pelatihan lebih cepat konvergen.

### 1.3 CLAHE (kanal L pada ruang warna LAB)
Pemerataan histogram biasa memakai fungsi distribusi kumulatif (CDF) histogram $h(j)$ dengan $L=256$ tingkat dan $N$ piksel:

$$T(k)=\operatorname{round}\!\left(\frac{L-1}{N}\sum_{j=0}^{k}h(j)\right)$$

**CLAHE** memotong histogram pada batas $\beta$ (`clipLimit`) agar derau tidak diperkuat berlebihan, lalu sisa potongannya dibagi rata:

$$E=\sum_{j}\max\bigl(h(j)-\beta,\,0\bigr),\qquad h'(j)=\min\bigl(h(j),\beta\bigr)+\frac{E}{L}$$

Fungsi $T$ dihitung dengan $h'$ pada tiap *tile* $4\times4$, lalu hasil antar-tile diinterpolasi bilinear.
Dipakai pada kanal $L$ (kecerahan) saja, supaya warna rambu tidak berubah.

### 1.4 Filtering Gaussian = konvolusi diskrit
$$(I*K)(i,j)=\sum_{u}\sum_{v}K(u,v)\,I(i-u,\;j-v)$$

Gaussian kontinu $G(x,y)=\dfrac{1}{2\pi\sigma^2}e^{-\frac{x^2+y^2}{2\sigma^2}}$. Untuk ukuran $3\times3$ OpenCV memakai kernel binomial yang mendekati Gaussian ($\sigma\approx0{,}8$) dan jumlahnya 1:

$$K=\frac{1}{16}\begin{pmatrix}1&2&1\\2&4&2\\1&2&1\end{pmatrix}$$

### 1.5 Segmentasi warna HSV + morfologi
Konversi RGB→HSV (dengan $R,G,B\in[0,1]$): $V=\max(R,G,B)$, $S=\dfrac{V-\min(R,G,B)}{V}$, dan $H$ berupa sudut warna.
Mask merah dan biru:

$$M(i,j)=\mathbb{1}\bigl[H\in[h_1,h_2]\ \wedge\ S\ge s_0\ \wedge\ V\ge v_0\bigr]$$

Erosi dan dilasi dengan elemen penstruktur $B$ ($3\times3$):

$$(M\ominus B)(x)=\min_{b\in B}M(x+b),\qquad (M\oplus B)(x)=\max_{b\in B}M(x+b)$$

*Opening* $=(M\ominus B)\oplus B$ menghapus bintik kecil; *closing* $=(M\oplus B)\ominus B$ menutup lubang.
Mask ini hanya untuk **visualisasi dan Auto-ROI**, bukan masukan model.

---

## 2. Arsitektur CNN

### 2.1 Konvolusi (sebenarnya *cross-correlation*, kernel tidak dibalik)
Untuk filter ke-$k$ berukuran $3\times3\times C_{in}$:

$$z_{i,j,k}=b_k+\sum_{c=1}^{C_{in}}\sum_{u=0}^{2}\sum_{v=0}^{2}W_{u,v,c,k}\;x_{i+u-1,\;j+v-1,\;c}\qquad(\text{padding "same"})$$

**Contoh hitung (satu posisi, satu kanal)** dengan kernel tepi vertikal (Sobel-x) dan $b=0$:

$$P=\begin{pmatrix}1&2&0\\0&1&3\\2&1&0\end{pmatrix},\quad W=\begin{pmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{pmatrix}$$
$$z=(-1)(1)+0+0\;+\;0+0+(2)(3)\;+\;(-1)(2)+0+0=-1+6-2=3$$

### 2.2 Aktivasi ReLU
$$a=\max(0,z)\;\Rightarrow\;\text{pada contoh } a=\max(0,3)=3,\qquad \frac{da}{dz}=\mathbb{1}[z>0]$$
Nonlinear (tanpanya banyak lapisan setara satu lapisan linear) dan murah dihitung.

### 2.3 Batch Normalization
Pada mini-batch $B$ dengan mean $\mu_B$ dan varians $\sigma_B^2$ per kanal:
$$\hat z=\frac{z-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y=\gamma\hat z+\beta$$
$\gamma,\beta$ dilatih; saat inferensi dipakai rata-rata bergerak $\mu,\sigma^2$ hasil pelatihan.

### 2.4 Max-pooling, Global Average Pooling, Dropout
$$p_{i,j}=\max_{u,v\in\{0,1\}}a_{2i+u,\,2j+v}\quad\text{(contoh: }\max\!\begin{pmatrix}3&1\\0&2\end{pmatrix}=3\text{)}$$
$$g_k=\frac{1}{HW}\sum_{i=1}^{H}\sum_{j=1}^{W}a_{i,j,k}\qquad(8\times8\times64\to 64)$$
$$\tilde g=\frac{m\odot g}{1-p_d},\quad m_k\sim\mathrm{Bernoulli}(1-p_d),\ p_d=0{,}3\quad(\text{hanya saat latih})$$
GAP menggantikan lapisan *flatten* besar sehingga parameter jauh lebih sedikit.

### 2.5 Dense dan softmax
$$s=Wg+b,\qquad p_c=\frac{e^{s_c}}{\sum_{j=1}^{K}e^{s_j}}=\frac{e^{s_c-\max_j s_j}}{\sum_j e^{s_j-\max_j s_j}}$$
(bentuk kanan stabil secara numerik; hasil sama). Sifat: $p_c>0$, $\sum_c p_c=1$.

**Contoh hitung:** $s=(2{,}0;\,1{,}0;\,0{,}1)$ → $e^{s}=(7{,}389;\,2{,}718;\,1{,}105)$, jumlah $=11{,}212$
→ $p=(0{,}659;\,0{,}242;\,0{,}099)$. Prediksi $\hat c=\arg\max_c p_c$ = kelas pertama.

### 2.6 Jumlah parameter dan beban komputasi
Konvolusi: $(3\cdot3\cdot C_{in}+1)\,C_{out}$. Dense: $(n_{in}+1)\,n_{out}$. BatchNorm: $4$ per kanal ($\gamma,\beta$ + 2 statistik).

| Lapisan | Perhitungan | Parameter | MAC |
|---|---|---|---|
| conv1 | $(27+1)\cdot16$ | 448 | $32\cdot32\cdot16\cdot27=442{.}368$ |
| conv2 | $(144+1)\cdot32$ | 4.640 | $16\cdot16\cdot32\cdot144=1{.}179{.}648$ |
| conv3 | $(288+1)\cdot64$ | 18.496 | $8\cdot8\cdot64\cdot288=1{.}179{.}648$ |
| BN (16+32+64 kanal)×4 | | 448 | – |
| Dense ($K=8$) | $(64+1)\cdot8$ | 520 | $64\cdot8=512$ |
| **Total** | | **24.552** | **≈ 2,80 juta MAC** |

(1 MAC = 1 perkalian + 1 penjumlahan ≈ 2 FLOP, sehingga ≈ 5,6 MFLOP per citra. Inilah alasan model ini disebut "ringan" dan latensinya kecil.)

---

## 3. Pelatihan

### 3.1 Loss: cross-entropy berbobot kelas
Untuk label *one-hot* $y$:
$$\mathcal{L}=-\frac{1}{N}\sum_{n=1}^{N}w_{y_n}\,\ln p_{n,y_n},\qquad w_c=\frac{N}{K\,N_c}$$
Bobot $w_c$ ("balanced") mengompensasi kelas yang jumlahnya tidak seimbang. Cross-entropy adalah *negative log-likelihood* dari model kategorikal, jadi meminimalkannya sama dengan *maximum likelihood*.
Contoh: jika kelas benar peluangnya $0{,}659$, loss $=-\ln0{,}659=0{,}417$.

### 3.2 Gradien softmax + cross-entropy
Dengan $\dfrac{\partial p_c}{\partial s_k}=p_c(\delta_{ck}-p_k)$:
$$\frac{\partial\mathcal L}{\partial s_k}=-\sum_c y_c\,(\delta_{ck}-p_k)=p_k\underbrace{\sum_c y_c}_{=1}-y_k=p_k-y_k$$
Contoh di atas: $(0{,}659-1;\ 0{,}242;\ 0{,}099)=(-0{,}341;\ 0{,}242;\ 0{,}099)$.

### 3.3 Backpropagation (aturan rantai)
Untuk bobot $W$ pada lapisan $\ell$: $\dfrac{\partial\mathcal L}{\partial W^{(\ell)}}=\dfrac{\partial\mathcal L}{\partial a^{(\ell)}}\cdot\dfrac{\partial a^{(\ell)}}{\partial z^{(\ell)}}\cdot\dfrac{\partial z^{(\ell)}}{\partial W^{(\ell)}}$.
Pada konvolusi, gradien bobot adalah korelasi antara masukan dan gradien keluaran:
$\dfrac{\partial\mathcal L}{\partial W_{u,v,c,k}}=\sum_{i,j}\dfrac{\partial\mathcal L}{\partial z_{i,j,k}}\,x_{i+u-1,\,j+v-1,\,c}$.

### 3.4 Optimizer Adam
Dengan gradien $g_t$, $\beta_1=0{,}9$, $\beta_2=0{,}999$, $\eta=10^{-3}$:
$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$$
$$\hat m_t=\frac{m_t}{1-\beta_1^t},\quad \hat v_t=\frac{v_t}{1-\beta_2^t},\qquad \theta_t=\theta_{t-1}-\eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$
Momentum ($m$) meredam osilasi; $v$ menyesuaikan langkah per parameter.

### 3.5 Penjadwalan learning rate dan *early stopping*
`ReduceLROnPlateau`: bila *val loss* tidak membaik selama 3 epoch, $\eta\leftarrow0{,}5\,\eta$. `EarlyStopping`: berhenti bila tidak membaik 6 epoch dan memulihkan bobot terbaik (mencegah *overfitting*).

### 3.6 Augmentasi = transformasi affine acak
Dengan pusat citra $c$, rotasi $\theta\sim U(-\theta_m,\theta_m)$ ($\theta_m=0{,}04\cdot2\pi\approx14{,}4^\circ$), skala $s\approx1\pm0{,}15$, geser $t\in\pm10\%$:
$$\begin{pmatrix}x'\\y'\end{pmatrix}=s\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}\begin{pmatrix}x-c_x\\y-c_y\end{pmatrix}+c+t$$
Kontras: $x'=(x-\bar x)f+\bar x$ dengan $f\in[0{,}8;1{,}2]$. Kecerahan: $x'=x+\delta$, $\delta\in[-0{,}2;0{,}2]$. Hasil dipotong ke $[0,1]$.
**Tidak ada flip horizontal**, karena mencerminkan "belok kiri" menghasilkan "belok kanan" (label berubah).

### 3.7 Split per *track* dan kebocoran data
Satu rambu fisik difoto 30 kali (*track*) dan foto-fotonya sangat mirip (korelasi $\rho$ tinggi). Ukuran sampel efektif:
$$n_{\text{eff}}\approx\frac{n}{1+(m-1)\rho},\qquad m=30,\ \rho=0{,}9\ \Rightarrow\ n_{\text{eff}}\approx\frac{n}{27{,}1}$$
Jika dipecah per gambar, foto "kembaran" masuk train dan test, sehingga akurasi uji terlalu optimis. Maka pemecahan dilakukan **per track** (70/15/15).

---

## 4. Evaluasi

### 4.1 Matriks konfusi dan metrik
$C_{ij}$ = jumlah data kelas sebenarnya $i$ yang diprediksi $j$.
$$\text{Akurasi}=\frac{\sum_i C_{ii}}{\sum_{i,j}C_{ij}},\quad P_c=\frac{C_{cc}}{\sum_i C_{ic}},\quad R_c=\frac{C_{cc}}{\sum_j C_{cj}}$$
$$F1_c=\frac{2P_cR_c}{P_c+R_c}=\frac{2\,TP}{2\,TP+FP+FN},\qquad \text{macro-F1}=\frac1K\sum_{c=1}^{K}F1_c$$
**Contoh:** $TP=45,\ FP=5,\ FN=10$ → $P=0{,}900$, $R=0{,}818$, $F1=\dfrac{90}{90+15}=0{,}857$.
Macro-F1 memberi bobot sama pada tiap kelas (peka terhadap kelas yang sulit).

### 4.2 Latensi
Total klasifikasi $T=T_{\text{pra}}+T_{\text{infer}}$ (Grad-CAM tidak dihitung). Dilaporkan rerata, median, dan persentil ke-95:
$$\hat x_{p}=x_{(k)}+(h-k)\bigl(x_{(k+1)}-x_{(k)}\bigr),\qquad h=(n-1)p+1,\ k=\lfloor h\rfloor$$
Median tahan terhadap *outlier* (misalnya panggilan pertama yang lambat); p95 menunjukkan kasus lambat yang masih wajar.

### 4.3 Uji ketahanan
Gangguan dibuat pada citra uji: gelap $x'=0{,}5x$; derau Gaussian $x'=x+\varepsilon$, $\varepsilon\sim\mathcal N(0,15^2)$; blur Gaussian $5\times5$. Penurunan akurasi $\Delta=\text{Akurasi}_{asli}-\text{Akurasi}_{gangguan}$ mengukur sensitivitas model.

### 4.4 Aturan penolakan (confidence threshold)
$$\hat c=\arg\max_c p_c,\qquad \text{keluaran}=\begin{cases}\hat c,&\max_c p_c\ge\tau\\\text{"tidak yakin"},&\text{selainnya}\end{cases}$$
Karena model hanya mengenal $K=8$ kelas, softmax *selalu* memberi peluang yang berjumlah 1, meski citranya bukan salah satu kelas. $\tau$ menyaring sebagian kasus itu, tetapi **bukan jaminan**.

---

## 5. Interpretasi

### 5.1 Feature map
Keluaran $a_{\cdot,\cdot,k}$ dari conv1 menunjukkan respons tiap filter (tepi, kontras, warna) terhadap citra.

### 5.2 Grad-CAM
Misalkan $A^k$ peta fitur ke-$k$ dari `last_conv` ($8\times8$) dan $y^c$ skor kelas $c$. Bobot kepentingan filter dan peta panasnya:
$$\alpha_k^c=\frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{i,j}},\qquad L^c=\operatorname{ReLU}\!\Bigl(\sum_k\alpha_k^c A^k\Bigr),\qquad \bar L^c=\frac{L^c}{\max L^c}$$
Peta $8\times8$ lalu diperbesar (bikubik) dan ditumpuk pada citra. *Catatan:* program memakai $y^c$ = peluang softmax; Grad-CAM asli memakai skor sebelum softmax.
Heatmap adalah alat bantu, bukan bukti sebab-akibat.

### 5.3 Auto-ROI
Kontur terbesar pada mask $M$ dengan luas $>0{,}5\%$ citra, kotak pembatasnya $(x,y,w,h)$ dibuat persegi dengan margin $m=0{,}15$:
$$\text{sisi}=\max(w,h)\,(1+2m),\qquad \text{pusat}=\bigl(x+\tfrac w2,\ y+\tfrac h2\bigr)$$

---

## 6. Peta rumus → kode

| Rumus | Fungsi | File |
|---|---|---|
| Area averaging, normalisasi | `resize_raw`, `normalize` | `preprocess.py` |
| CLAHE + Gaussian | `enhance` | `preprocess.py` |
| HSV + morfologi | `hsv_mask` | `preprocess.py` |
| Auto-ROI | `auto_roi` | `preprocess.py` |
| Konvolusi, BN, pool, GAP, softmax | `build_model` | `model_utils.py` |
| Augmentasi affine | `make_augmenter` | `model_utils.py` |
| Grad-CAM | `gradcam` | `model_utils.py` |
| Split per track | `split_by_track` | `dataset.py` |
| Bobot kelas, Adam, loss | `compute_class_weight`, `model.compile/fit` | `train.py` |
| Akurasi, P/R/F1, konfusi | `classification_report`, `confusion_matrix` | `train.py` |
| Latensi (mean/median/p95) | `time.perf_counter`, `np.percentile` | `train.py`, `app.py` |

---

## 7. Skrip video (±10 menit, tugas matematika)

> Tips: tampilkan rumus di slide, lalu tunjukkan kodenya/dashboard sebagai bukti. Angka di bawah dapat diganti dengan hasil proyekmu.

**[0:00–0:45] Pembukaan.**
*Layar:* judul, foto rambu. *Narasi:* "Komputer melihat gambar sebagai matriks angka. Pada video ini saya menunjukkan matematika di balik program yang mengenali rambu lalu lintas: dari piksel, konvolusi, softmax, sampai cara kita menilai kebenarannya."

**[0:45–2:00] Citra sebagai data dan pembagian data.**
*Layar:* §0 dan §3.7. *Narasi:* "Citra berwarna adalah tensor $H\times W\times3$. Kita memakai 8 kelas dari GTSRB. Satu rambu difoto 30 kali sehingga foto-foto itu hampir kembar. Dengan ukuran sampel efektif $n/(1+(m-1)\rho)$, bila $\rho=0{,}9$ datanya setara hanya $n/27$. Karena itu data dibagi per rambu fisik, bukan per gambar, agar akurasi uji tidak palsu."

**[2:00–3:30] Pra-proses.**
*Layar:* §1.1–1.4 + dashboard tab Prediksi (gambar 1→3). *Narasi:* "Pertama, citra diperkecil ke 32×32 dengan rata-rata area, lalu dibagi 255. Kedua, CLAHE memotong histogram pada batas $\beta$ lalu membagi sisanya rata agar kontras naik tanpa memperkuat derau. Ketiga, konvolusi dengan kernel $\frac1{16}[1,2,1;2,4,2;1,2,1]$ yang menghaluskan citra." *Demo:* tunjukkan kernel di tab Matematika.

**[3:30–4:30] Segmentasi warna.**
*Layar:* §1.5 + gambar mask. *Narasi:* "Rambu dominan merah dan biru. Di ruang HSV, mask adalah fungsi indikator pada rentang H, S, V. Erosi mengambil minimum, dilasi mengambil maksimum, opening menghapus bintik. Mask ini membantu visualisasi dan mencari lokasi rambu, tetapi bukan masukan CNN."

**[4:30–6:30] Inti CNN.**
*Layar:* §2.1–2.6, tabel parameter di tab Matematika. *Narasi:* "Konvolusi menggeser kernel 3×3 dan menjumlahkan hasil kali. Contoh: patch $P$ dan kernel tepi $W$ menghasilkan $-1+6-2=3$. ReLU menjaga nilai positif. Max-pool mengambil maksimum 2×2, GAP merata-ratakan peta fitur menjadi 64 angka. Dense mengubahnya menjadi skor $s$, dan softmax mengubah skor menjadi peluang: untuk $s=(2;1;0{,}1)$ didapat $(0{,}659;0{,}242;0{,}099)$. Seluruh model hanya 24.552 parameter dan ±2,8 juta MAC, makanya ringan."

**[6:30–8:00] Belajar dari data.**
*Layar:* §3.1–3.6. *Narasi:* "Loss adalah cross-entropy berbobot, $-\ln p$ pada kelas benar. Gradiennya sederhana: $p-y$. Gradien ini dirambatkan mundur dengan aturan rantai, lalu Adam memperbarui bobot memakai momentum dan skala per parameter. Agar model tahan variasi, data latih diaugmentasi dengan transformasi affine; flip dilarang karena belok kiri dan kanan akan tertukar."

**[8:00–9:00] Evaluasi.**
*Layar:* §4 + tab Evaluasi Model (confusion matrix). *Narasi:* "Matriks konfusi menghitung prediksi per kelas. Dari situ ada akurasi, precision, recall, dan F1. Contoh: TP 45, FP 5, FN 10 memberi F1 0,857. Latensi dilaporkan sebagai median dan persentil ke-95. Ada juga uji ketahanan: gelap, blur, derau."

**[9:00–9:45] Interpretasi.**
*Layar:* §5.2 + heatmap. *Narasi:* "Grad-CAM mengalikan setiap peta fitur dengan rata-rata gradiennya, menjumlahkan, lalu ReLU. Hasilnya peta panas yang menunjukkan area citra yang paling memengaruhi keputusan."

**[9:45–10:30] Penutup dan batasan.**
*Layar:* §4.4 + tab Laporan. *Narasi:* "Model hanya mengenal 8 kelas dan softmax selalu berjumlah satu, jadi ada ambang kepercayaan, tetapi itu bukan jaminan. Data berasal dari rambu Jerman, dan latensi diukur di satu perangkat. Karena itu hasilnya prototipe indikatif, bukan sertifikasi alat. Terima kasih."
