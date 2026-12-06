# LOG INTERAKSI LLM — KELOMPOK [Nama Kelompok]

**Proyek:** Kemiripan Habitat Badak Jawa — Semenanjung Ujung Kulon vs Alas Purwo (dan lokasi kandidat lain)
dengan Vision Transformer Minimalis + Masked Autoencoder (dari nol)
**LLM:** Claude (Anthropic), lewat claude.ai, dengan akses browser (Claude in Chrome) untuk menjalankan Kaggle
**Tautan Sesi Chat:** [tempel share link percakapan claude.ai di sini]
**Anggota:**
1. Rayvaldo Ryzantha Damaysa (2311102224) — Prompt Engineer & LLM Navigator
2. Luthfi Adi Harianto (2311102172) — Training Loop & Hyperparameter Tuning Engineer + Lead Dokumentarian & Error Handler
3. Bhara Yudha Pamungkas (2311102186) — Data Pipeline & Preprocessing Engineer

> Catatan kejujuran: pada sesi ini LLM tidak hanya memberi saran kode. LLM juga menulis kode, menguji bagian model
> secara lokal dengan data sintetis, dan menjalankan notebook di Kaggle lewat browser milik anggota kelompok, atas
> instruksi kelompok. Kode login Earth Engine ditempel sendiri oleh anggota kelompok. Seluruh prompt kelompok,
> keputusan, dan eror tercatat di bawah sesuai urutan kejadian.

---

## SESI 1 — Pemilihan Topik & Rancangan

- **Tanggal Sesi:** 02/12/2026
- **Target Modul:** Topik, arsitektur, sumber data

### 1. TAHAP INISIASI
| # | Prompt Kelompok | Alasan Khusus | Output Model (ringkas) |
|---|---|---|---|
| 1 | "kalo ditambah tentang berita yang terbaru ini tentang pemetaan badak bercula satu di ujung kulon ( luas, total populasi dan sumber daya alam di bawahnya serta ciri khas tempat ujung kulon dibandingkan alas purwo kaya iklim dll apakah cocok untuk tempat habitat baru untuk badak bercula satu ) menurut mu gimana?" | Isu habitat kedua badak jawa sedang ramai (November 2026) | LLM mencari berita terbaru: populasi 80–100 ekor (YABI, Sept 2026), TNUK > 105 ribu ha darat+laut, polemik Wilayah Usaha Pertambangan di perairan sekitar TNUK (dibantah ESDM), Alas Purwo belum dikaji BRIN. Saran: populasi & kandungan emas tidak bisa diukur dari satelit; yang bisa diukur adalah kemiripan lingkungan. |
| 2 | "buatkan sebagai proyek terpisah" | Ingin proyek mandiri | LLM bertanya 3 hal: tujuan, metode, siapa yang menjalankan |
| 3 | Jawaban: "tugas ini ( ikuti aturan dari pdf pertama yang ku kirim )", metode "Keduanya (perbandingan + model)", "kamu jalankan gunakan chrome ku , serta jalankan di kaagle" | Harus memenuhi panduan PDF (model CV/generatif dari nol, fine-tuning, log, Git) | Rancangan: **ViT minimalis** (ada di daftar PDF) dengan **pretraining Masked Autoencoder** (rekonstruksi = bagian generatif) lalu **fine-tuning** klasifikasi habitat. Ditambah analisis deskriptif iklim. |

**Keputusan desain utama (hasil diskusi dengan LLM):**
- **Label tanpa titik lokasi badak.** Data lokasi badak dirahasiakan untuk mencegah perburuan, jadi label positif = seluruh Semenanjung Ujung Kulon (poligon), label negatif = daratan Jawa lain. Konsekuensinya, skor model berarti *kemiripan lingkungan dengan habitat saat ini*, bukan kelayakan habitat.
- **Input 24 kanal per patch 32×32 piksel (30 m ≈ 1 km²):** 6 band Sentinel-2 musim kemarau, NDVI kemarau & hujan, curah hujan tahunan/jumlah bulan kering/hujan bulan terkering (CHIRPS), suhu (ERA5-Land), elevasi & lereng (NASADEM), tutupan pohon 2024 (Hansen), air permukaan (JRC), jarak sungai (HydroSHEDS), 7 kelas WorldCover.
- **ViT:** token 4×4 piksel → 64 token, dimensi 192, 6 blok, 6 head. Encoder 1,87 M parameter; MAE (encoder + decoder 2 blok) 2,22 M parameter. Multi-head self-attention ditulis sendiri (tanpa `nn.MultiheadAttention`).
- **Eksperimen:** A = ViT tanpa pretraining; B = ViT + MAE; C = regresi logistik (baseline non-deep-learning); D = B tanpa 4 kanal iklim (untuk melihat kemiripan bentang alam saja). Tiap eksperimen ViT diulang 3 seed.
- **Lokasi uji yang tidak pernah dipakai untuk training:** Gunung Honje (bagian timur TNUK), Alas Purwo, Halimun-Salak, Cikepuh (3 lokasi yang pernah dikaji BRIN), Meru Betiri, Baluran.

---

## SESI 2 — Data Pipeline (Earth Engine) & Penanganan Eror

- **Tanggal Sesi:** 02–03/12/2026
- **Target Modul:** Bagian 3–6 notebook (koneksi, wilayah, lapisan lingkungan, pengumpulan patch)

### 1. TAHAP INISIASI
- **Prompt Kelompok:** (lanjutan jawaban Sesi 1) "kamu jalankan gunakan chrome ku , serta jalankan di kaagle"
- **Alasan Khusus:** Kuota GPU Colab sebelumnya habis; Kaggle memberi 30 jam GPU per minggu. Data diambil langsung dari Earth Engine, disimpan ke Google Drive lewat Drive API (pola yang sudah terbukti di proyek sawit).
- **Output Model:** Notebook 16 bagian + `tools/smoke_test.py` yang menjalankan Bagian 7–16 dengan data sintetis, sehingga bug bentuk tensor/loss tertangkap sebelum memakai kuota GPU.

### 2. TAHAP PENANGANAN EROR / DEBUGGING

**Eror 1 — Bug tertangkap uji cepat sebelum dijalankan (data sintetis)**
- **Temuan:** (a) `ESA/WorldCover/v200` adalah *ImageCollection*, bukan *Image*; (b) fungsi `to_float` memakai faktor skala 24 kanal untuk subset 3 kanal (RGB) sehingga *broadcast* salah; (c) di skrip uji, kurung kurawal di dalam f-string dan data negatif sintetis yang semuanya jatuh di satu ubin menyebabkan `IndexError` karena validasi negatif kosong.
- **Solusi:** `ee.ImageCollection(...).first()`, parameter `ch` pada `to_float`, skrip uji diperbaiki dan data sintetis disebar ke banyak ubin.
- **Pelajaran:** Uji cepat lokal murah dan menangkap bug sebelum menghabiskan kuota GPU.

**Eror 2 — Kotak label memotong semenanjung**
- **Gejala:** Peta cek wilayah (Bagian 4.3) menunjukkan tonjolan pantai utara semenanjung (± 105,33–105,38° BT, 6,63–6,70° LS) tidak ikut berlabel.
- **Solusi:** Kotak diganti poligon 6 titik yang ikut mencakup tonjolan utara tetapi tetap tanpa Pulau Panaitan. Diverifikasi ulang lewat peta.
- **Pelajaran:** Selalu periksa label spasial secara visual.

**Peringatan 3 — Aset usang**
- **Pesan:** `DeprecationWarning: ... UMD/hansen/global_forest_change_2024_v1_12 ... superseded by ..._2025_v1_13` dan `FAO/GAUL/2015/level1 ... superseded by FAO/GAUL/2025/level1`.
- **Solusi:** Hansen diganti ke v1_13. GAUL 2015 tetap dipakai (hanya untuk batas pulau Jawa; nama kolom versi 2025 belum diperiksa).

**Eror 4 — Statistik lokasi di Earth Engine berjalan > 40 menit tanpa hasil**
- **Gejala:** Sel `reduceRegion` rata-rata 24 kanal untuk 7 lokasi (sampai 877 km²) tidak selesai.
- **Prompt perbaikan (analisis LLM):** Komposit median Sentinel-2 untuk wilayah luas terlalu berat untuk satu permintaan interaktif.
- **Solusi:** Earth Engine hanya menghitung curah hujan bulanan (CHIRPS, skala 5 km) dan luas daratan. Statistik lain dihitung dari patch 30 m yang memang diunduh di Bagian 6 (tabel 7.1).

**Eror 5 — Editor Kaggle macet "Draft Session Starting..." setelah halaman di-refresh**
- **Gejala:** Setelah refresh saat sel sedang berjalan, editor tidak bisa tersambung lagi; tab kedua juga tidak berhasil.
- **Solusi:** Sesi dihentikan, notebook baru diimpor, login Earth Engine diulang (kode ditempel lagi oleh anggota kelompok). Sejak itu halaman tidak pernah di-refresh saat sel berjalan, dan progres dipantau lewat file yang muncul di Google Drive.
- **Pelajaran:** Jangan me-refresh editor notebook saat kernel sibuk.

**Eror 6 — Pengumpulan patch sangat lambat (patch 32×32 satu per satu)**
- **Gejala:** Setelah ± 8 menit, belum ada 250 dari ± 300 patch positif yang selesai.
- **Analisis:** Earth Engine menghitung per ubin internal 256×256 piksel, jadi meminta 1 patch 32×32 hampir sama mahalnya dengan 64 patch.
- **Solusi:** Fungsi `fetch_block` meminta ubin 256×256 (8×8 sel) sekaligus lalu memotongnya menjadi 64 patch; kalau gagal, ubin dipecah 4 secara rekursif dan disambung lagi (diuji lokal dengan `computePixels` tiruan). Negatif & data tanpa label diambil sebagai ubin acak (maks. 40/50 patch per ubin), dan split validasi negatif dilakukan per ubin agar patch bertetangga tidak bocor.

**Eror 7 — Masih lambat setelah per ubin: akar masalah `filterBounds` yang hilang**
- **Gejala:** 12 ubin positif tidak selesai dalam 7 menit.
- **Prompt perbaikan:** LLM mengukur waktu tiap lapisan secara terpisah lewat konsol kernel Kaggle untuk satu patch.
- **Hasil pengukuran:** WorldCover 0,3 dtk; air & CHIRPS 0,4 dtk; suhu 0,5 dtk; DEM & hutan 0,4 dtk; jarak sungai 1,0 dtk; NDVI hujan 3,1 dtk; **komposit Sentinel-2 kemarau > 3,5 menit**.
- **Analisis:** Koleksi Sentinel-2 hanya difilter tanggal, tidak difilter wilayah, sehingga Earth Engine memindai metadata citra seluruh dunia.
- **Solusi:** Menambahkan `.filterBounds(JAVA_BOX)` → satu patch 4,4 dtk; satu ubin 256×256 berisi 24 kanal termasuk Cloud Score+ 3 tahun **12,9 dtk**. Masker awan Cloud Score+ dipakai kembali (sempat diganti SCL saat mencari penyebab).
- **Pelajaran:** Ukur dulu, baru optimasi. Penyebab lambat ternyata satu baris filter, bukan ukuran data.

**Eror 8 — Thread lama tetap mengirim permintaan setelah sel dihentikan**
- **Analisis:** `KeyboardInterrupt` menghentikan thread utama, tetapi worker `ThreadPoolExecutor` tetap memproses antrean dan membebani kuota Earth Engine.
- **Solusi:** Kernel di-restart (*Restart & clear cell outputs*). Kredensial Earth Engine tersimpan di disk sesi sehingga tidak perlu login ulang.

**Hasil Sesi 2 — Dataset terkumpul (03/12/2026 UTC, ± 15 menit setelah perbaikan)**

| Kelompok | Jumlah patch (≈ km²) | Keterangan |
|---|---|---|
| Positif — Semenanjung Ujung Kulon | 295 | 267 train / 28 val (blok spasial 0,05°) |
| Negatif — Jawa | ± 2.400 (5 shard) | ± 60 ubin acak, separuh berpusat di hutan lebat |
| Tanpa label (pretraining MAE) | ± 2.500 (5 shard) | ± 60 ubin acak lain |
| Lokasi uji | Honje 232, Alas Purwo 466, Halimun-Salak 932, Cikepuh 84, Meru Betiri 574, Baluran 283 | tidak dipakai training |

---

## SESI 3 — Training, Fine-tuning & Evaluasi

- **Tanggal Sesi:** 03/12/2026
- **Target Modul:** Bagian 7–16 (preprocessing, ViT, MAE, fine-tuning, evaluasi, visualisasi)

### 1. TAHAP INISIASI
- **Konfigurasi (GPU T4, Kaggle):** MAE 150 epoch, batch 128, AdamW lr 1e-3 (warmup 10 epoch + cosine), *mask ratio* 75%. Fine-tuning 40 epoch, batch 64 seimbang 50:50 (WeightedRandomSampler), lr encoder 2e-4 / head 1e-3 (B, D), lr 5e-4 (A). Seed 42, 7, 2026. Satu epoch MAE ± 1,8 detik.
- **Pretraining MAE:** loss rekonstruksi (MSE token tertutup) validasi turun dari 0,105 ke titik terendah ± 0,0154 sekitar epoch 56–60, lalu naik sedikit ke 0,0169 di epoch 150 sementara loss train terus turun ke 0,0109 → *overfitting* ringan. Rekonstruksi berhasil mengisi garis pantai dan tepi hutan yang ditutup (`mae_rekonstruksi.png`).

### 2. TAHAP PENANGANAN EROR / DEBUGGING

**Masalah 9 — Validasi jenuh: semua model ROC-AUC = 1,0**
- **Gejala:** A, B, C, dan D mencapai ROC-AUC dan PR-AUC 1,0 sejak epoch 1–3 (28 positif, ± 460 negatif di validasi).
- **Analisis:** Memisahkan Semenanjung Ujung Kulon dari bagian Jawa lain terlalu mudah, bahkan tanpa kanal iklim (D), sehingga metrik validasi tidak bisa membedakan model.
- **Solusi:** Ditambah Bagian 14.1: skor rata-rata tiap lokasi uji dan simpangan bakunya antar seed untuk A, B, D. Sebagai pembanding lapangan dipakai Gunung Honje, yang sudah dijadikan Javan Rhino Study and Conservation Area (JRSCA) dan rutin dipakai badak dari semenanjung (International Rhino Foundation).
- **Pelajaran:** Metrik yang jenuh bukan bukti model bagus; perlu pengujian di luar distribusi training.

**Eror 10 — `RuntimeManagementError: Unable to find the runtime management service.`**
- **Analisis:** Kaggle juga memasang modul `google.colab`, jadi `runtime.unassign()` terpanggil padahal bukan di Colab (eror yang sama seperti di proyek sawit). Terjadi setelah semua hasil tersimpan.
- **Solusi:** Kondisi diganti menjadi `runtime is not None and not IS_KAGGLE`.

**Catatan lain:** Kaggle berulang kali menampilkan "Failed to save draft" karena notebook pernah dibuka di dua tab. Tidak memengaruhi eksekusi; sumber notebook tersimpan di repo (`src/`) dan hasil di Google Drive.

### 3. HASIL

**Validasi spasial (rata-rata 3 seed)**

| Model | ROC-AUC | PR-AUC | F1@0,5 |
|---|---|---|---|
| A — ViT tanpa pretraining | 1,000 | 1,000 | 1,000 |
| B — ViT + MAE | 1,000 | 1,000 | 1,000 |
| C — regresi logistik | 1,000 | 1,000 | 0,982 |
| D — ViT + MAE tanpa iklim | 1,000 | 1,000 | 1,000 |

**Skor kemiripan dengan habitat badak (rata-rata patch; ± simpangan baku antar 3 seed)**

| Lokasi | A tanpa pretraining | B + MAE | D + MAE tanpa iklim | % patch skor ≥ 0,5 (B) |
|---|---|---|---|---|
| Semenanjung Ujung Kulon *(sebagian data training)* | 1,000 ± 0,000 | 0,994 ± 0,004 | 0,994 ± 0,004 | 100 |
| Gunung Honje (JRSCA) | 0,481 ± 0,061 | **0,872 ± 0,025** | 0,630 ± 0,098 | 89 |
| **Alas Purwo** | 0,025 ± 0,018 | **0,422 ± 0,170** | 0,613 ± 0,182 | 35 |
| Cikepuh | 0,070 ± 0,030 | 0,181 ± 0,060 | 0,104 ± 0,065 | 13 |
| Meru Betiri | 0,001 ± 0,001 | 0,070 ± 0,051 | 0,361 ± 0,105 | 0 |
| Baluran | 0,001 ± 0,001 | 0,030 ± 0,022 | 0,077 ± 0,024 | 0 |
| Halimun-Salak | 0,000 ± 0,000 | 0,015 ± 0,014 | 0,005 ± 0,005 | 0 |

**Perbandingan lingkungan (rata-rata daratan; hujan dari CHIRPS 2016–2025)**

| Lokasi | Luas darat (km²) | Hujan/tahun (mm) | Bulan < 100 mm | Bulan terkering (mm) | Suhu (°C) | Elevasi (m) | Tutupan pohon 2024 (%) |
|---|---|---|---|---|---|---|---|
| Semenanjung Ujung Kulon | 279 | 3.208 | 0 | 128 | 26,8 | 66 | 90 |
| Gunung Honje | 214 | 3.598 | 0 | 138 | 26,1 | 225 | 87 |
| Alas Purwo | 436 | 1.909 | 3 (Jul–Sep) | 32 | 26,2 | 153 | 81 |
| Halimun-Salak | 877 | 4.417 | 0 | 155 | 22,4 | 1.011 | 86 |
| Cikepuh | 81 | 3.337 | 0 | 112 | 25,4 | 84 | 57 |
| Meru Betiri | 524 | 2.246 | 4 | 31 | 23,9 | 381 | 83 |
| Baluran | 265 | 1.919 | 5 | 13 | 26,8 | 199 | 29 |

---

## SESI 4 — Analisis Hasil

### 1. Seberapa mirip Alas Purwo dengan Ujung Kulon?
**Sebagian mirip, tetapi iklimnya berbeda jauh.** Dengan semua kanal (B), skor rata-rata Alas Purwo 0,42 dan hanya 35% patch-nya di atas 0,5. Tanpa kanal iklim (D), skornya naik ke 0,61. Artinya, bentang alam Alas Purwo (tutupan hutan 81%, NDVI, topografi dataran rendah) cukup mirip, dan yang paling membedakan adalah iklim: curah hujan Alas Purwo ± 60% dari Ujung Kulon, ada 3 bulan kering (Juli–September) dengan bulan terkering 32 mm, sedangkan Ujung Kulon tidak punya bulan di bawah 100 mm. Heatmap selisih faktor menunjukkan hal yang sama: perbedaan terbesar ada di hujan tahunan (−2,1σ), jumlah bulan kering (+2,3σ), dan hujan bulan terkering (−2,2σ). Ini penting karena badak bergantung pada air dan kubangan sepanjang tahun.

Data WorldCover menunjukkan padang rumput hanya ± 0,2% luas Alas Purwo, jadi anggapan bahwa Alas Purwo didominasi savana terbuka tidak didukung data ini. Savana Sadengan memang ada, tetapi kecil dibanding total luasnya.

### 2. Apakah pretraining MAE membantu?
Validasi tidak bisa menjawab karena semua model 1,0. Di lokasi uji, perbedaannya jelas. Model A (tanpa pretraining) hampir hanya mengenali Ujung Kulon itu sendiri: Gunung Honje yang bersebelahan hanya 0,48 dan Alas Purwo 0,03. Model B memberi kemiripan bertingkat: Honje 0,87, Alas Purwo 0,42, Cikepuh 0,18, sisanya rendah. Gunung Honje adalah satu-satunya pembanding lapangan yang kami punya, karena kawasan ini sudah dikelola sebagai JRSCA dan dipakai badak, jadi skor tinggi di Honje adalah perilaku yang diharapkan. Dengan dasar itu, pretraining MAE membuat model lebih bisa menggeneralisasi dan tidak sekadar menghafal lokasi training. Ini satu pembanding saja, bukan uji statistik.

### 3. Lokasi lain
- **Halimun-Salak** hampir 0 karena dataran tinggi (rata-rata 1.011 m, 22°C), padahal data training hanya berisi habitat dataran rendah. Skor rendah ini mencerminkan keterbatasan model, bukan bukti bahwa badak tidak bisa hidup di sana (badak jawa dulu juga tercatat di pegunungan Jawa).
- **Cikepuh** iklimnya mirip Ujung Kulon, tetapi tutupan pohonnya hanya 57%.
- **Meru Betiri** dan **Baluran** sama keringnya dengan Alas Purwo atau lebih kering. Baluran juga paling banyak lahan terbuka (rumput 5%, tani 13%, tutupan pohon 29%).

### 4. Keterbatasan
- Label adalah satu wilayah (semenanjung), bukan titik keberadaan badak. Model mengukur **kemiripan dengan habitat saat ini**, bukan kelayakan habitat. Kelayakan juga bergantung pada pakan, keamanan dari perburuan, penyakit, konflik dengan manusia, dan kajian lapangan.
- Variasi antar seed di Alas Purwo besar (± 0,17), jadi angka 0,42 bersifat indikatif.
- Validasi jenuh, sehingga tidak ada metrik kuantitatif yang membedakan A dan B selain perilaku di lokasi uji.
- MAE sedikit *overfit* setelah ± epoch 60; *early stopping* belum dipakai.
- Populasi badak dan kandungan mineral di sekitar Ujung Kulon tidak bisa diukur dari citra satelit, jadi tidak dihitung dalam proyek ini.

---

## SESI 5 — Penjelasan per Bagian & Kesimpulan Translokasi

- **Tanggal Sesi:** 03/12/2026
- **Target Modul:** Notebook (markdown penjelasan) dan Bagian 17 Kesimpulan

### 1. TAHAP INISIASI
| Prompt Kelompok | Alasan Khusus | Output Model (ringkas) |
|---|---|---|
| "tambahkan penjelasan setiap bagian. dan tambahkan kesimpulan apakah memungkinkan badak bercula satu dipindahkan dari ujung kulon ke alas purwo dan bisa beradaptasi ataukah lebih besar kemungkinan punah. terakhir update ke drive ku" | Notebook harus bisa dipahami pembaca dan menjawab pertanyaan awal proyek | (1) Tiap bagian diberi sel **Penjelasan** (apa yang dilakukan dan mengapa) dan sel **Interpretasi hasil** berisi angka dari run 03/12/2026; notebook bertambah dari 65 menjadi 75 sel. (2) LLM mencari literatur & berita: kebutuhan air/kubangan harian, sebaran historis badak di Jawa Timur, risiko tsunami, kematian badak Musofa pasca-translokasi (Nov 2025), status kajian Kemenhut/BRIN. (3) Bagian 17 Kesimpulan ditambahkan. (4) File diperbarui di Google Drive `badak_vit`. |

### 2. Isi kesimpulan (ringkas)
- Alas Purwo **mungkin** menjadi habitat kedua, tetapi belum layak segera dan bukan kandidat termirip (Gunung Honje 0,87 vs Alas Purwo 0,42 ± 0,17).
- Pembeda utama adalah air (3 bulan kering, hujan ± 60% dari Ujung Kulon), bukan hutan.
- Data tidak mendukung klaim "pasti punah" maupun "pasti beradaptasi". Risiko kepunahan spesies terbesar justru dari populasi tunggal di satu lokasi.
- Saran: perkuat Honje/JRSCA → kajian lapangan air & kubangan musim kemarau di Alas Purwo → uji kesehatan & uji coba kecil.

### 3. Catatan verifikasi
- Smoke test dengan data sintetis tetap lulus setelah penambahan sel markdown.
- Angka interpretasi dicocokkan dengan `tabel_lokasi.csv`, `tabel_A_B_D_lokasi.csv`, `tabel_skor_lokasi.csv`, dan `heatmap_selisih_faktor.png`.
- Ada perbedaan angka di media: sebagian berita menyebut curah hujan Alas Purwo 1.000–1.500 mm dengan kemarau hingga 6 bulan, sedangkan CHIRPS 2016–2025 memberi ± 1.900 mm dengan 3 bulan < 100 mm. Perbedaan bisa karena periode data dan definisi bulan kering; kami memakai CHIRPS karena konsisten untuk semua lokasi.
- Perkiraan populasi juga berbeda antar sumber: ± 50 (IUCN/IRF) dan 80–100 (Kemenhut/YABI).
