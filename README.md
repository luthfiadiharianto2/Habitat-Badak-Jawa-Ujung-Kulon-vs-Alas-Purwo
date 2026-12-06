# Kemiripan Habitat Badak Jawa: Ujung Kulon vs Alas Purwo

Proyek 1 Vibe Coding — model generatif/CV dari nol berkolaborasi dengan LLM.

## Anggota kelompok

| Nama | NIM | Peran |
|---|---|---|
| Rayvaldo Ryzantha Damaysa | 2311102224 | Prompt Engineer & LLM Navigator |
| Luthfi Adi Harianto | 2311102172 | Training Loop & Hyperparameter Tuning Engineer + Lead Dokumentarian & Error Handler |
| Bhara Yudha Pamungkas | 2311102186 | Data Pipeline & Preprocessing Engineer |

Panduan menyebut 4 peran untuk 4 anggota. Kelompok ini 3 orang, jadi satu anggota memegang dua peran.

**Pertanyaan:** seberapa mirip lingkungan Taman Nasional Alas Purwo (dan kawasan lain di Jawa) dengan habitat badak jawa
saat ini di Semenanjung Ujung Kulon, kalau dilihat dari citra satelit, iklim, topografi, dan tutupan lahan?

**Metode:**
1. **Analisis deskriptif**: curah hujan bulanan (CHIRPS 2016–2025), luas, suhu, elevasi, tutupan hutan per lokasi.
2. **Model**: Vision Transformer minimalis yang ditulis dari nol, di-*pretrain* sebagai **Masked Autoencoder**
   (merekonstruksi 75% patch yang ditutup), lalu di-*fine-tune* untuk membedakan patch Semenanjung Ujung Kulon dari
   patch Jawa lain. Skor model untuk lokasi yang tidak pernah dilihat saat training dibaca sebagai **skor kemiripan**.

> **Penting:** model ini mengukur *kemiripan lingkungan dengan habitat badak saat ini*, **bukan kelayakan habitat**.
> Keputusan translokasi bergantung pada kajian lapangan (pakan, keamanan, penyakit, sosial), yang tidak bisa diganti
> oleh citra satelit. Lokasi badak tidak dipakai sama sekali (dirahasiakan untuk mencegah perburuan).

## Hasil utama

![Skor kemiripan per lokasi](hasil/grafik_skor_lokasi.png)

| Lokasi | Hujan/tahun | Bulan < 100 mm | Tutupan pohon | Skor B (ViT + MAE) | Skor D (tanpa iklim) |
|---|---|---|---|---|---|
| Semenanjung Ujung Kulon | 3.208 mm | 0 | 90% | 0,99 *(data training)* | 0,99 |
| Gunung Honje (JRSCA) | 3.598 mm | 0 | 87% | **0,87 ± 0,03** | 0,63 ± 0,10 |
| **Alas Purwo** | **1.909 mm** | **3 (Jul–Sep)** | 81% | **0,42 ± 0,17** | **0,61 ± 0,18** |
| Cikepuh | 3.337 mm | 0 | 57% | 0,18 ± 0,06 | 0,10 ± 0,07 |
| Meru Betiri | 2.246 mm | 4 | 83% | 0,07 ± 0,05 | 0,36 ± 0,11 |
| Baluran | 1.919 mm | 5 | 29% | 0,03 ± 0,02 | 0,08 ± 0,02 |
| Halimun-Salak | 4.417 mm | 0 | 86% | 0,02 ± 0,01 | 0,01 ± 0,01 |

± = simpangan baku antar 3 seed. Tabel lengkap ada di `hasil/`.

**Ringkasnya:**
- **Alas Purwo mirip sebagian.** Bentang alamnya (hutan dataran rendah 81%, NDVI tinggi) cukup mirip; tanpa kanal iklim skornya 0,61. Pembeda utamanya iklim: hujan sekitar 40% lebih sedikit dan ada 3 bulan kering (Agustus ± 32 mm). Ujung Kulon tidak punya bulan di bawah 100 mm. Ketersediaan air dan kubangan di musim kemarau adalah hal yang perlu dikaji di lapangan.
- **Gunung Honje paling mirip (0,87).** Ini sesuai dengan kenyataan di lapangan: Honje sudah dijadikan JRSCA dan dipakai badak dari semenanjung. Lokasi ini berfungsi sebagai pembanding bahwa skor model masuk akal.
- **Pretraining MAE membantu generalisasi.** Tanpa MAE (model A), Honje hanya 0,48 dan Alas Purwo 0,03, artinya model menghafal semenanjung. Dengan MAE, kemiripan menjadi bertingkat.
- **Halimun-Salak skornya rendah karena dataran tinggi** (± 1.000 m, 22°C). Ini keterbatasan model yang hanya belajar dari habitat dataran rendah, bukan bukti bahwa lokasi itu tidak cocok.

| | |
|---|---|
| ![Heatmap selisih faktor](hasil/heatmap_selisih_faktor.png) | ![Curah hujan bulanan](hasil/grafik_hujan_bulanan.png) |
| ![Peta kemiripan](hasil/peta_kemiripan_lokasi.png) | ![Rekonstruksi MAE](hasil/mae_rekonstruksi.png) |

## Kesimpulan: bisakah badak jawa dipindahkan ke Alas Purwo?

**Memungkinkan, tetapi belum layak untuk segera dilakukan, dan Alas Purwo bukan pilihan pertama menurut data ini.**

- **Tidak ada bukti badak pasti punah kalau dipindah.** Hutan Alas Purwo mirip, luas daratannya lebih besar dari
  semenanjung, dan badak jawa dulu tersebar sampai Jawa Timur pada ketinggian 2–2.135 m. Penelitian historis (Granger dkk. 2026)
  menyebut badak jawa sebenarnya generalis ekologi, sehingga model yang hanya belajar dari habitat saat ini cenderung
  meremehkan lokasi lain.
- **Tidak ada bukti badak pasti beradaptasi.** Perbedaan terbesar ada pada air: hujan ± 40% lebih sedikit, 3 bulan kering
  (Agustus ± 32 mm), dan sungai lebih jauh. Padahal badak minum dan berkubang setiap hari. Hanya 35% wilayah Alas Purwo
  dinilai mirip ketika iklim diperhitungkan.
- **Risiko punah sebagai spesies terutama datang dari semua badak berada di satu tempat** (tsunami, Anak Krakatau,
  daya dukung yang hampir penuh). Karena itu populasi kedua tetap dibutuhkan; pertanyaannya di mana dan bagaimana.
  Translokasi sendiri berisiko: badak Musofa mati pada November 2025 setelah dipindah di dalam Ujung Kulon.
- **Urutan yang disarankan data ini:** perkuat Gunung Honje/JRSCA (paling mirip, skor 0,87) → kaji lapangan Alas Purwo
  dengan fokus air, kubangan, dan pakan saat kemarau di blok berskor tinggi → pemeriksaan kesehatan dan uji coba kecil.

Pembahasan lengkap ada di Bagian 17 notebook. Proyek ini memakai data satelit, bukan survei lapangan, sehingga
tidak menggantikan kajian resmi BRIN dan Kementerian Kehutanan.

## Data (24 kanal, piksel 30 m, patch 32×32 ≈ 1 km²)

| Sumber (Google Earth Engine) | Kanal |
|---|---|
| Sentinel-2 SR Harmonized + Cloud Score+, 2023–2025 | B2, B3, B4, B8, B11, B12 (median kemarau Jun–Okt), NDVI kemarau & hujan (Des–Mar) |
| CHIRPS pentad 2016–2025 | hujan tahunan, jumlah bulan < 100 mm, hujan bulan terkering |
| ERA5-Land bulanan | suhu udara rata-rata |
| NASADEM | elevasi, lereng |
| Hansen Global Forest Change v1.13 | tutupan pohon 2000 dikurangi kehilangan s.d. 2024 |
| JRC Global Surface Water | frekuensi air permukaan |
| HydroSHEDS Free Flowing Rivers | jarak ke sungai (maks. 20 km) |
| ESA WorldCover v200 | 7 kelas (pohon, semak, rumput, lahan tani, bangunan, rawa, mangrove) |
| WDPA, FAO GAUL 2015 | batas kawasan konservasi, batas pulau Jawa |

**Label:** positif = Semenanjung Ujung Kulon (WDPA ∩ poligon semenanjung, tanpa Pulau Panaitan); negatif = daratan Jawa
di luar semenanjung (buffer 5 km) dan di luar 6 lokasi uji (buffer 3 km). Split validasi bersifat spasial (blok 0,05°
untuk positif, per ubin untuk negatif).

## Model

| Komponen | Detail |
|---|---|
| ViT encoder (dari nol) | patch 4×4 → 64 token + CLS, dim 192, 6 blok pre-norm, 6 head, MLP ×2 — **1,87 M parameter** |
| MAE | *mask ratio* 75%, decoder 2 blok dim 128 (0,35 M), loss MSE pada token tertutup |
| Fine-tuning | CLS → Linear, BCE, batch seimbang 50:50, lr encoder 2e-4 / head 1e-3, 40 epoch, checkpoint terbaik per PR-AUC validasi |
| Eksperimen | A tanpa pretraining · B + MAE · C regresi logistik · D + MAE tanpa 4 kanal iklim; seed 42, 7, 2026 |

## Cara menjalankan

1. Buka `notebooks/Proyek_Badak_ViT.ipynb` di **Kaggle** (GPU T4, Internet ON) atau Colab.
2. Jalankan sel Bagian 3: klik tautan login Earth Engine, salin kode, tempel di sel `KODE_AUTH`, jalankan lagi.
   Proyek Google Cloud harus terdaftar di Earth Engine (`PROJECT_ID`). **Kosongkan `KODE_AUTH` sebelum notebook dibagikan.**
3. *Run all*. Hasil disimpan ke Google Drive `badak_vit/hasil`. Waktu ± 1,5 jam (pengumpulan data ± 15 menit, MAE ± 5 menit, fine-tuning 9 model, evaluasi).
4. Untuk menguji cepat tanpa GPU/Earth Engine: `python tools/smoke_test.py` (data sintetis).
5. Mengubah kode: edit `src/Proyek_Badak_ViT.py`, lalu `python tools/build_notebook.py`.

## Struktur repo

```
src/Proyek_Badak_ViT.py      sumber notebook (format # %%)
notebooks/                   notebook hasil build
tools/build_notebook.py      .py → .ipynb
tools/smoke_test.py          uji Bagian 7–16 dengan data sintetis
hasil/                       grafik & tabel dari run Kaggle 03/12/2026
LOG_INTERAKSI_LLM.md         log interaksi dengan LLM (format panduan)
```

## Keterbatasan

- Label berupa wilayah, bukan titik keberadaan badak, sehingga skor = kemiripan, bukan kelayakan.
- Validasi jenuh (ROC-AUC 1,0 untuk semua model), jadi perbandingan model memakai lokasi uji dan variasi antar seed.
- Variasi antar seed untuk Alas Purwo besar (± 0,17).
- Hanya habitat dataran rendah yang dipelajari, sehingga lokasi pegunungan dinilai rendah.
- Data populasi badak dan potensi mineral tidak bisa diukur dari satelit dan tidak dimodelkan.

## Konteks berita (Desember 2026)

- Populasi badak jawa diperkirakan 80–100 ekor (YABI, September 2026). Hasil metode album 2023: 81 individu.
- Kemenhut menyatakan Alas Purwo masih dikaji dan badak tidak akan dipindahkan tanpa kajian ilmiah. BRIN mencatat Alas Purwo belum termasuk lokasi yang pernah dikaji (Honje & Halimun-Salak 2009; Cikepuh & Cikeusik 2015).
- Penetapan Wilayah Usaha Pertambangan di perairan sekitar TNUK (Kepmen ESDM, Februari 2026) menuai kritik dari Walhi dan JATAM. Kementerian ESDM menyatakan taman nasional bukan area tambang dan belum ada izin yang terbit. Proyek ini tidak menilai isu tersebut.

## Daftar pustaka (2021–2026)

Daftar lengkap ada di Bagian 18 notebook. Acuan utama metode dan data:

1. Dosovitskiy dkk. (2021). *An image is worth 16x16 words: Transformers for image recognition at scale.* ICLR 2021. arXiv:2010.11929.
2. He dkk. (2022). *Masked autoencoders are scalable vision learners.* CVPR 2022, 16000–16009. arXiv:2111.06377.
3. Cong dkk. (2022). *SatMAE: Pre-training transformers for temporal and multi-spectral satellite imagery.* NeurIPS 2022. arXiv:2207.08051.
4. Muñoz-Sabater dkk. (2021). *ERA5-Land: a state-of-the-art global reanalysis dataset for land applications.* Earth System Science Data 13(9), 4349–4383. doi:10.5194/essd-13-4349-2021.
5. Zanaga dkk. (2022). *ESA WorldCover 10 m 2021 v200.* Zenodo. doi:10.5281/zenodo.7254221.
6. Pasquarella dkk. (2023). *Comprehensive quality assessment of optical satellite imagery using weakly supervised video learning.* CVPRW 2023. doi:10.1109/CVPRW59228.2023.00206.
7. Granger dkk. (2026). *Historical baselines reveal suitable conservation landscapes for Javan and Sumatran rhinoceros.* Current Biology 36(6), 1571–1579. doi:10.1016/j.cub.2026.02.001.
8. Nardelli & Robovský (2022). *New data on the ecology and conservation of the Javan rhinoceros.* Gazella 49, 182–205.
9. Virtriana dkk. (2023). *The land cover change effect for Javan rhinoceros site suitability.* ISPRS Archives XLVIII-M-3-2023, 255–259. doi:10.5194/isprs-archives-XLVIII-M-3-2023-255-2023.

Proyek ini tidak mengimplementasikan SatMAE; yang dipakai MAE standar. Model ditulis ulang dari nol berdasarkan gagasan makalah, bukan disalin dari kode lain.

## Lisensi data

Sentinel-2 (Copernicus, terbuka), CHIRPS (CC BY 4.0), ERA5-Land (Copernicus License), NASADEM (NASA, domain publik),
Hansen GFC (CC BY 4.0), JRC GSW (CC BY 4.0), HydroSHEDS (lisensi HydroSHEDS), ESA WorldCover (CC BY 4.0),
WDPA (UNEP-WCMC, non-komersial), FAO GAUL (non-komersial).
