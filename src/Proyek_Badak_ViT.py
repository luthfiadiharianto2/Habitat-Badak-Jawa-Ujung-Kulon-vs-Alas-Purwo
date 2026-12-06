# %% [markdown]
# # Kemiripan Habitat Badak Jawa: Ujung Kulon vs Alas Purwo
# ## Vision Transformer Minimalis + Masked Autoencoder (dari nol)
#
# **Proyek Kelompok — Vibe Coding Generative AI from Scratch**
#
# Badak jawa (*Rhinoceros sondaicus*, badak bercula satu) kini hanya hidup di **Semenanjung Ujung Kulon**, Banten.
# Pemerintah sedang menjajaki **habitat kedua**, dan **Taman Nasional Alas Purwo** (Banyuwangi) ikut disebut.
# Notebook ini menjawab satu pertanyaan yang bisa diukur dari satelit:
#
# > **Seberapa mirip lingkungan Alas Purwo (dan lokasi kandidat lain) dengan habitat badak di Ujung Kulon?**
#
# **Model:** Vision Transformer (ViT) minimalis yang ditulis dari nol, dilatih dua tahap:
# 1. **Pretraining generatif (Masked Autoencoder):** 75% potongan peta lingkungan ditutup, ViT belajar merekonstruksinya.
# 2. **Fine-tuning:** encoder hasil pretraining dilatih membedakan patch Semenanjung Ujung Kulon dari patch lain di Jawa.
#
# Skor model = **kemiripan lingkungan dengan habitat badak saat ini**, *bukan* jaminan kelayakan habitat.
# Kelayakan sungguhan juga bergantung pada pakan, keamanan dari perburuan, penyakit, dan kajian lapangan.
#
# | Bagian | Isi | Runtime |
# |---|---|---|
# | 1–3 | Library, konfigurasi, koneksi Earth Engine & Drive | CPU / GPU |
# | 4 | Wilayah studi & lapisan lingkungan | CPU / GPU |
# | 5 | Klimatologi curah hujan & luas lokasi | CPU / GPU |
# | 6 | Pengumpulan patch (Earth Engine → Drive) | CPU / GPU (sekali) |
# | 7–8 | Memuat data, EDA, preprocessing | GPU |
# | 9–10 | Arsitektur ViT & MAE, loss & metrik | GPU |
# | 11 | Pretraining MAE (rekonstruksi) | GPU |
# | 12 | Fine-tuning A/B/D + baseline C | GPU |
# | 13–15 | Evaluasi, peta kemiripan per lokasi, visualisasi | GPU |
#
# **Sumber data (sekunder, lisensi terbuka):** Copernicus Sentinel-2 (ESA/UE), CHIRPS (UCSB-CHG), ERA5-Land (ECMWF/Copernicus),
# NASADEM (NASA), Hansen Global Forest Change (UMD), ESA WorldCover 2021, JRC Global Surface Water, HydroSHEDS (WWF),
# WDPA (UNEP-WCMC). **Tidak memakai titik lokasi badak**: data itu dirahasiakan demi mencegah perburuan,
# jadi label hanya berupa wilayah semenanjung.

# %% [markdown]
# ---
# ## Anggota Kelompok & Pembagian Tugas
#
# | No | Nama | NIM | Peran (sesuai contoh job desk di Panduan Proyek) |
# |---|---|---|---|
# | 1 | **Rayvaldo Ryzantha Damaysa** | 2311102224 | Prompt Engineer & LLM Navigator |
# | 2 | **Luthfi Adi Harianto** | 2311102172 | Training Loop & Hyperparameter Tuning Engineer + Lead Dokumentarian & Error Handler |
# | 3 | **Bhara Yudha Pamungkas** | 2311102186 | Data Pipeline & Preprocessing Engineer (pencarian dan penyiapan dataset) |
#
# Panduan menyebut 4 peran untuk kelompok 4 orang. Kelompok ini 3 orang, jadi satu anggota memegang dua peran.
#
# | Peran | Tanggung jawab di proyek ini | Bagian notebook |
# |---|---|---|
# | Prompt Engineer & LLM Navigator | Mengarahkan interaksi dengan LLM, menyusun strategi arsitektur (ViT + MAE), menjaga konsistensi logika kode | Bagian 9, dan prompt di `LOG_INTERAKSI_LLM.md` |
# | Data Pipeline & Preprocessing Engineer | Mencari dan menyiapkan dataset (sumber Earth Engine, label, pembagian train/val/uji), normalisasi, ukuran input (shape) sesuai arsitektur | Bagian 4–8 |
# | Training Loop & Hyperparameter Tuning Engineer | Loss, loop pretraining MAE dan fine-tuning, tuning learning rate dan batch size, pencatatan metrik | Bagian 10–13 |
# | Lead Dokumentarian & Error Handler | Mengompilasi Log Interaksi LLM, mengubah pesan eror menjadi prompt perbaikan, menyusun penjelasan, kesimpulan, dan laporan akhir | `LOG_INTERAKSI_LLM.md`, penjelasan tiap bagian, Bagian 17 |
#
# Kode ditulis lewat Vibe Coding bersama LLM (Claude) dan seluruh interaksinya dicatat di `LOG_INTERAKSI_LLM.md`.

# %% [markdown]
# ---
# ## Bagian 1 — Instalasi & Import Library
# **Penjelasan.** Bagian ini menyiapkan alat kerja:
# - `earthengine-api` untuk mengambil citra satelit dan data iklim langsung dari Google Earth Engine (tanpa mengunduh file besar manual).
# - **PyTorch** untuk membangun dan melatih Vision Transformer. Semua lapisan model ditulis sendiri di Bagian 9;
#   PyTorch hanya dipakai untuk operasi dasar (perkalian matriks, `Linear`, `LayerNorm`, optimizer).
# - **scikit-learn** hanya untuk baseline regresi logistik dan menghitung metrik (ROC-AUC, PR-AUC, F1).
# - `IS_KAGGLE` mendeteksi apakah notebook berjalan di Kaggle atau Colab, karena folder kerja dan cara mematikan sesi berbeda.
#
# Output yang diharapkan: versi PyTorch, versi Earth Engine, dan nama GPU (di Kaggle: *Tesla T4*).

# %%
!pip -q install --upgrade earthengine-api

# %%
import os, glob, math, json, time, random, io
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

import ee
IS_KAGGLE = os.path.exists("/kaggle")
try:
    from google.colab import runtime
except ImportError:
    runtime = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, "| Earth Engine API", ee.__version__)
print("Device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "(CPU)",
      "| Platform:", "Kaggle" if IS_KAGGLE else "Colab/lokal")

# %% [markdown]
# ---
# ## Bagian 2 — Konfigurasi
# **Penjelasan.** Semua pengaturan penting dikumpulkan di satu tempat supaya mudah diubah:
# - **Satu sampel = patch 32 × 32 piksel × 30 m ≈ 1 km × 1 km.** Ukuran ini cukup besar untuk menangkap
#   pola bentang alam (tepi hutan, sungai, pantai) tetapi cukup kecil supaya satu kawasan menghasilkan ratusan sampel.
# - **24 kanal (`BANDS`)** adalah "gambar" berlapis yang dibaca model: warna citra, kehijauan vegetasi, iklim, topografi,
#   hutan, air, dan tutupan lahan. Urutannya tetap supaya kanal ke-*k* selalu berarti hal yang sama.
# - **`SCALE`** dipakai untuk menyimpan nilai desimal (misalnya NDVI 0,79) sebagai bilangan bulat `int16`
#   (7900) sehingga file data 4× lebih kecil. Nilai `MISSING = -32768` menandai piksel kosong (awan/laut).
# - **`CLIMATE`** = 4 kanal iklim yang nanti sengaja dihapus pada eksperimen D, untuk melihat kemiripan
#   bentang alam saja.
# - **`N_NEG`, `N_UNLAB`** = jumlah patch pembanding dan patch tanpa label; `SEED` membuat hasil bisa diulang.

# %%
PROJECT_ID = "sawit-pix2pix"                       # Cloud project Earth Engine (nonkomersial) yang sudah terdaftar
DRIVE_FOLDER = "badak_vit"                         # MyDrive/badak_vit
ROOT = os.environ.get("BADAK_ROOT") or ("/kaggle/working/badak_vit" if IS_KAGGLE else "/content/badak_vit")
DATA_DIR, OUT_DIR = f"{ROOT}/data", f"{ROOT}/hasil"
QUICK = os.environ.get("BADAK_QUICK") == "1"       # mode uji cepat (debugging), bukan untuk hasil akhir

# --- Grid patch: 32 × 32 piksel × 30 m ≈ 1 km × 1 km
PATCH = 32
RES_DEG = 30 / 111_319.49                          # 30 m di ekuator (derajat)
CELL = PATCH * RES_DEG
TILE = 8                                           # 1 permintaan Earth Engine = ubin 8×8 sel = 256×256 piksel (64 patch)

# --- Kanal lingkungan (urutan = urutan kanal input model) dan faktor skala penyimpanan int16
BANDS = ["B2", "B3", "B4", "B8", "B11", "B12",                       # Sentinel-2 musim kemarau
         "ndvi_kemarau", "ndvi_hujan",                                 # kehijauan vegetasi 2 musim
         "hujan_tahunan", "bulan_kering", "hujan_min_bulanan", "suhu", # iklim
         "elevasi", "lereng",                                          # topografi
         "hutan_2024", "air_permukaan", "jarak_sungai",               # hutan & air
         "wc_pohon", "wc_semak", "wc_rumput", "wc_lahan_tani", "wc_bangunan", "wc_rawa", "wc_mangrove"]
SCALE = np.array([1] * 6 + [10000, 10000, 1, 100, 1, 100, 1, 100, 1, 1, 0.1] + [1] * 7, dtype=np.float32)
CLIMATE = [BANDS.index(b) for b in ["hujan_tahunan", "bulan_kering", "hujan_min_bulanan", "suhu"]]
N_CH, MISSING = len(BANDS), -32768

# --- Jumlah patch
N_NEG = 2400                                       # patch Jawa non-habitat (separuh hutan lebat, separuh lainnya)
N_UNLAB = 3000                                     # patch Jawa tanpa label untuk pretraining MAE
SHARD = 500
WORKERS = 12

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# %% [markdown]
# ---
# ## Bagian 3 — Koneksi Earth Engine & Google Drive
# Sel pertama menampilkan tautan login. Buka, pilih akun, centang semua izin, salin kodenya, lalu tempel ke
# `KODE_AUTH` di sel kedua dan jalankan lagi. Izin yang sama dipakai untuk menyimpan data & hasil ke Drive lewat Drive API.
# **Hapus isi `KODE_AUTH` dan output sel ini sebelum notebook dibagikan.**
#
# **Penjelasan.** Earth Engine dan Google Drive butuh izin akun Google. Login dilakukan sekali; kredensial lalu disimpan
# di disk sesi sehingga *restart kernel* tidak perlu login ulang. Setelah terhubung, notebook membuat folder
# `MyDrive/badak_vit/data` (patch mentah) dan `MyDrive/badak_vit/hasil` (grafik, tabel, model). Fungsi `sync_from_drive`
# mengunduh data yang sudah pernah dikumpulkan, jadi kalau sesi Kaggle terputus pekerjaan bisa dilanjutkan tanpa
# mengambil ulang data dari Earth Engine. Endpoint *high-volume* dipakai karena notebook mengirim ratusan permintaan paralel.

# %%
from ee import oauth
os.makedirs(DATA_DIR, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)
T_START = time.time()
CRED_PATH = oauth.get_credentials_path()
if os.path.exists(CRED_PATH):
    print("Kredensial Earth Engine sudah ada → lewati login.")
elif "FLOW" not in globals():
    FLOW = oauth.Flow("notebook")
    print("1) Buka tautan ini, pilih akun, centang semua izin, salin kodenya:\n\n" + FLOW.auth_url)
    print("\n2) Tempel kode ke KODE_AUTH di sel berikut, lalu jalankan sel itu.")
else:
    print("Tautan sudah dibuat; tempel kodenya ke KODE_AUTH di sel berikut.")

# %%
KODE_AUTH = ""   # ← tempel kode verifikasi di antara tanda kutip

if not os.path.exists(CRED_PATH):
    if not KODE_AUTH.strip():
        raise RuntimeError("Isi KODE_AUTH dengan kode dari tautan di atas, lalu jalankan lagi.")
    FLOW.save_code(KODE_AUTH.strip())
ee.Initialize(project=PROJECT_ID, opt_url="https://earthengine-highvolume.googleapis.com")
print(ee.String("Earth Engine siap").getInfo())

# %%
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

def get_credentials():
    try:
        return ee.data.get_persistent_credentials()
    except Exception:
        from google.oauth2.credentials import Credentials
        info = json.load(open(CRED_PATH))
        return Credentials(None, refresh_token=info["refresh_token"], token_uri="https://oauth2.googleapis.com/token",
                           client_id=info.get("client_id"), client_secret=info.get("client_secret"),
                           scopes=info.get("scopes"))

drv = build("drive", "v3", credentials=get_credentials(), cache_discovery=False)

def drive_folder(name, parent="root"):
    q = (f"name='{name}' and mimeType='application/vnd.google-apps.folder' "
         f"and '{parent}' in parents and trashed=false")
    found = drv.files().list(q=q, fields="files(id)").execute()["files"]
    if found:
        return found[0]["id"]
    body = {"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent]}
    return drv.files().create(body=body, fields="id").execute()["id"]

def drive_files(folder_id):
    out, token = {}, None
    while True:
        r = drv.files().list(q=f"'{folder_id}' in parents and trashed=false", pageToken=token,
                             fields="nextPageToken, files(id, name, size)", pageSize=1000).execute()
        out.update({f["name"]: f for f in r["files"]}); token = r.get("nextPageToken")
        if not token:
            return out

ROOT_ID = drive_folder(DRIVE_FOLDER)
FOLDER_ID = {DATA_DIR: drive_folder("data", ROOT_ID), OUT_DIR: drive_folder("hasil", ROOT_ID)}
_uploaded = {}

def upload(path):
    """Unggah/timpa satu file lokal ke folder Drive yang sesuai."""
    folder, name = FOLDER_ID[os.path.dirname(path)], os.path.basename(path)
    media = MediaFileUpload(path, resumable=True, chunksize=64 * 1024 * 1024)
    existing = drive_files(folder).get(name)
    if existing:
        drv.files().update(fileId=existing["id"], media_body=media).execute()
    else:
        drv.files().create(body={"name": name, "parents": [folder]}, media_body=media, fields="id").execute()
    _uploaded[path] = os.path.getmtime(path)

def sync_to_drive(local_dir):
    """Unggah file yang baru/berubah sejak unggahan terakhir."""
    for f in sorted(os.listdir(local_dir)):
        p = f"{local_dir}/{f}"
        if os.path.isfile(p) and _uploaded.get(p) != os.path.getmtime(p):
            upload(p)

def sync_from_drive(local_dir):
    """Unduh file dari Drive yang belum ada di disk lokal (melanjutkan sesi sebelumnya)."""
    n = 0
    for name, meta in drive_files(FOLDER_ID[local_dir]).items():
        p = f"{local_dir}/{name}"
        if os.path.exists(p) and os.path.getsize(p) == int(meta.get("size", -1)):
            continue
        with io.FileIO(p, "wb") as fh:
            dl = MediaIoBaseDownload(fh, drv.files().get_media(fileId=meta["id"]), chunksize=64 * 1024 * 1024)
            done = False
            while not done:
                _, done = dl.next_chunk()
        _uploaded[p] = os.path.getmtime(p); n += 1
    print(f"{local_dir}: {n} file diunduh dari Drive")

sync_from_drive(DATA_DIR); sync_from_drive(OUT_DIR)
print("Google Drive siap → MyDrive/" + DRIVE_FOLDER)

# %% [markdown]
# ---
# ## Bagian 4 — Wilayah Studi & Lapisan Lingkungan
# ### 4.1 Wilayah
# - **Habitat badak (label positif):** Semenanjung Ujung Kulon, yaitu bagian Taman Nasional Ujung Kulon di barat tanah genting
#   Karang Ranjang–Laban (± 105,47° BT), termasuk tonjolan pantai utara sampai ± 6,63° LS. Pulau Panaitan tidak termasuk.
# - **Lokasi uji (tidak pernah dipakai untuk training):** Gunung Honje (bagian timur TN Ujung Kulon), Alas Purwo, Halimun-Salak,
#   Cikepuh, Meru Betiri, dan Baluran. Batas diambil dari WDPA; kalau nama tidak ditemukan, dipakai kotak perkiraan.
# - **Latar belakang (label negatif) & data tanpa label:** daratan Pulau Jawa di luar semua wilayah di atas (+ penyangga).
#
# **Penjelasan.** Kami tidak punya titik lokasi badak (dirahasiakan), jadi seluruh **semenanjung** dianggap "habitat badak".
# Gunung Honje sengaja dipisahkan dari label walaupun masih satu taman nasional: Honje sudah dijadikan
# *Javan Rhino Study and Conservation Area* (JRSCA) dan dipakai badak, sehingga bisa menjadi **pembanding** apakah
# model memberi skor tinggi pada habitat yang memang dipakai badak. Lokasi uji lain dipilih karena pernah dikaji
# sebagai habitat kedua (Halimun-Salak, Cikepuh) atau karena disebut dalam berita (Alas Purwo), ditambah dua taman
# nasional dataran rendah lain di Jawa Timur (Meru Betiri, Baluran) sebagai pembanding.
# Penyangga 5 km / 3 km mencegah patch di tepi kawasan masuk ke data negatif dan "membocorkan" jawaban.

# %%
land = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("datamask").eq(1).rename("land")
gaul = ee.FeatureCollection("FAO/GAUL/2015/level1").filter(ee.Filter.eq("ADM0_NAME", "Indonesia"))
JAVA_BOX = ee.Geometry.Rectangle([105.05, -8.85, 114.65, -5.80])
java_prov = gaul.filterBounds(JAVA_BOX).filter(ee.Filter.inList("ADM1_NAME", ["Bali", "Lampung"]).Not())
print("Provinsi Jawa (GAUL):", java_prov.aggregate_array("ADM1_NAME").getInfo())
JAVA = java_prov.geometry().intersection(JAVA_BOX, ee.ErrorMargin(500))

wdpa = ee.FeatureCollection("WCMC/WDPA/current/polygons").filter(ee.Filter.eq("ISO3", "IDN")).filterBounds(JAVA_BOX)

def wdpa_geom(keyword, fallback_box):
    fc = wdpa.filter(ee.Filter.stringContains("NAME", keyword))
    names = fc.aggregate_array("NAME").getInfo()
    if not names:
        print(f"  {keyword}: tidak ada di WDPA → kotak perkiraan {fallback_box}")
        return ee.Geometry.Rectangle(fallback_box)
    print(f"  {keyword}: WDPA {sorted(set(names))}")
    return fc.geometry().dissolve(ee.ErrorMargin(100))

uk_park = wdpa_geom("Ujung Kulon", [105.10, -6.95, 105.75, -6.50])
SITE_GEOM = {
    "ujung_kulon": uk_park.intersection(                 # badan semenanjung + tonjolan pantai utara, tanpa Panaitan
        ee.Geometry.Polygon([[[105.19, -6.89], [105.47, -6.89], [105.47, -6.62], [105.30, -6.62],
                              [105.30, -6.70], [105.19, -6.70]]]), ee.ErrorMargin(50)),
    "honje":       uk_park.intersection(ee.Geometry.Rectangle([105.47, -6.95, 105.75, -6.60]), ee.ErrorMargin(50)),
    "alas_purwo":    wdpa_geom("Alas Purwo",  [114.30, -8.80, 114.62, -8.45]),
    "halimun_salak": wdpa_geom("Halimun",     [106.30, -6.90, 106.80, -6.55]),
    "cikepuh":       wdpa_geom("Cikepuh",     [106.40, -7.32, 106.55, -7.20]),
    "meru_betiri":   wdpa_geom("Meru Betiri", [113.65, -8.55, 113.98, -8.33]),
    "baluran":       wdpa_geom("Baluran",     [114.33, -7.95, 114.50, -7.75]),
}
SITE_NAME = {"ujung_kulon": "Semenanjung Ujung Kulon", "honje": "Gunung Honje", "alas_purwo": "Alas Purwo",
             "halimun_salak": "Halimun-Salak", "cikepuh": "Cikepuh", "meru_betiri": "Meru Betiri", "baluran": "Baluran"}
TEST_SITES = [s for s in SITE_GEOM if s != "ujung_kulon"]

excl = SITE_GEOM["ujung_kulon"].buffer(5000)
for s in TEST_SITES:
    excl = excl.union(SITE_GEOM[s].buffer(3000), ee.ErrorMargin(100))
JAVA_TRAIN = JAVA.difference(excl, ee.ErrorMargin(100))
print("Wilayah siap.")

# %% [markdown]
# ### 4.2 Lapisan lingkungan (24 kanal)
# | Kelompok | Kanal | Sumber |
# |---|---|---|
# | Citra musim kemarau (Jun–Okt 2023–2025) | B2, B3, B4, B8, B11, B12 | Sentinel-2 SR + masker awan Cloud Score+ |
# | Vegetasi | NDVI kemarau, NDVI hujan (Des–Mar) | Sentinel-2 |
# | Iklim 2016–2025 | curah hujan tahunan, jumlah bulan kering (<100 mm), hujan bulan terkering, suhu rata-rata | CHIRPS, ERA5-Land |
# | Topografi | elevasi, kemiringan lereng | NASADEM |
# | Hutan & air | tutupan pohon 2024, frekuensi air permukaan, jarak ke sungai | Hansen, JRC, HydroSHEDS |
# | Tutupan lahan | 7 kelas one-hot (pohon, semak, rumput, lahan tani, bangunan, rawa, mangrove) | ESA WorldCover 2021 |
#
# **Penjelasan — mengapa faktor-faktor ini?** Badak jawa minum dan berkubang **setiap hari**; kubangan dipakai untuk
# mendinginkan tubuh dan membuang parasit. Karena itu kanal yang berhubungan dengan air (curah hujan, jumlah bulan kering,
# hujan bulan terkering, air permukaan, jarak ke sungai) menjadi bagian penting. Badak juga hidup di hutan dataran rendah
# yang lembap dan bertajuk rapat, sehingga tutupan pohon, NDVI dua musim, elevasi, lereng, dan suhu ikut dimasukkan.
# NDVI musim hujan vs kemarau menunjukkan apakah vegetasi tetap hijau sepanjang tahun (penting untuk pakan).
# Piksel yang selalu berawan di satu musim diisi dengan musim lain supaya tidak banyak data kosong.

# %%
def s2_median(months_from, months_to):
    """Median Sentinel-2 SR 2023–2025 untuk bulan tertentu, awan dibuang dengan Cloud Score+.
    filterBounds(JAVA_BOX) WAJIB: tanpa itu Earth Engine memindai metadata citra seluruh dunia
    (1 patch 32×32 butuh > 3,5 menit; dengan filter, 1 ubin 256×256 berisi 24 kanal hanya ±13 detik)."""
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(JAVA_BOX)
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(JAVA_BOX)
           .filterDate("2023-01-01", "2026-01-01")
           .filter(ee.Filter.calendarRange(months_from, months_to, "month"))
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 80))
           .linkCollection(cs, ["cs_cdf"])
           .map(lambda im: im.updateMask(im.select("cs_cdf").gte(0.60))))
    return col.select(["B2", "B3", "B4", "B8", "B11", "B12"]).median()

dry, wet = s2_median(6, 10), s2_median(12, 3)             # calendarRange(12, 3) = Des, Jan, Feb, Mar
s2_dry, s2_wet = dry.unmask(wet), wet.unmask(dry)         # piksel yang selalu berawan di satu musim diisi musim lain
ndvi = lambda im: im.normalizedDifference(["B8", "B4"])

chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/PENTAD").filterDate("2016-01-01", "2026-01-01")
rain_month = ee.Image.cat([chirps.filter(ee.Filter.calendarRange(m, m, "month")).sum().divide(10).rename(f"m{m:02d}")
                           for m in range(1, 13)])     # klimatologi: rata-rata hujan per bulan (mm)
temp = (ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate("2016-01-01", "2026-01-01")
        .select("temperature_2m").mean().subtract(273.15))
dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")

gfc = ee.Image("UMD/hansen/global_forest_change_2025_v1_13")
forest24 = gfc.select("treecover2000").where(gfc.select("lossyear").gt(0), 0)   # tutupan pohon 2000 dikurangi kehilangan 2001–2024
water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
rivers = ee.FeatureCollection("WWF/HydroSHEDS/v1/FreeFlowingRivers").filterBounds(JAVA_BOX)
river_dist = rivers.distance(searchRadius=20000, maxError=50).unmask(20000)
wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
wc_onehot = ee.Image.cat([wc.eq(v) for v in [10, 20, 30, 40, 50, 90, 95]]).unmask(0)

ENV = ee.Image.cat([
    s2_dry, ndvi(s2_dry), ndvi(s2_wet),
    rain_month.reduce(ee.Reducer.sum()), rain_month.lt(100).reduce(ee.Reducer.sum()), rain_month.reduce(ee.Reducer.min()),
    temp, dem, ee.Terrain.slope(dem),
    forest24, water, river_dist, wc_onehot,
]).toFloat().rename(BANDS)
ENV_FETCH = ENV.unmask(-9999)                            # piksel kosong ditandai -9999, diisi saat preprocessing
print(len(BANDS), "kanal:", BANDS)

# %% [markdown]
# ### 4.3 Cek wilayah semenanjung
# Peta kasar (300 m) untuk memastikan kotak label benar-benar memotong semenanjung di tanah genting, tanpa Pulau Panaitan.
#
# **Cara membaca peta:** merah = semenanjung (label positif), hijau terang = Gunung Honje (lokasi uji), hijau gelap = daratan lain.
# Pada percobaan pertama tonjolan pantai utara semenanjung tidak ikut merah; batasnya lalu diganti poligon 6 titik
# (lihat log interaksi, Eror 2).

# %%
def coarse(img, box, res):
    x0, y0, x1, y1 = box
    req = {"expression": img, "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": int((x1 - x0) / res), "height": int((y1 - y0) / res)},
                    "affineTransform": {"scaleX": res, "shearX": 0, "translateX": x0, "shearY": 0, "scaleY": -res, "translateY": y1},
                    "crsCode": "EPSG:4326"}}
    return ee.data.computePixels(req)

box = [105.05, -6.98, 105.80, -6.45]
paint = lambda g: ee.Image(0).paint(ee.FeatureCollection([ee.Feature(g)]), 1)
arr = coarse(ee.Image.cat([land, paint(SITE_GEOM["ujung_kulon"]).rename("uk"), paint(SITE_GEOM["honje"]).rename("hj")]).toFloat(),
             box, 300 * RES_DEG / 30)
vis = np.stack([arr["uk"] * 0.9, arr["land"] * 0.45 + arr["hj"] * 0.5, arr["land"] * 0.3], -1).astype(np.float32)
plt.figure(figsize=(9, 6)); plt.imshow(np.clip(vis, 0, 1), extent=[box[0], box[2], box[1], box[3]])
plt.title("Merah = Semenanjung Ujung Kulon (label), kuning-hijau = Gunung Honje (uji)"); plt.xlabel("° BT"); plt.ylabel("° LS")
plt.savefig(f"{OUT_DIR}/peta_wilayah_ujung_kulon.png", dpi=130, bbox_inches="tight"); plt.show()

# %% [markdown]
# ---
# ## Bagian 5 — Klimatologi Curah Hujan & Luas Lokasi
# Hanya curah hujan bulanan (CHIRPS, ±5 km) dan luas daratan yang dihitung di Earth Engine karena ringan.
# Statistik lingkungan lain (hutan, NDVI, tutupan lahan, dll.) dihitung di Bagian 7 dari patch 30 m yang sudah diunduh,
# sehingga tidak ada komputasi komposit Sentinel-2 yang berat untuk wilayah luas.

# %%
rain_path = f"{OUT_DIR}/tabel_hujan_bulanan.csv"
if os.path.exists(rain_path):
    rain_tab = pd.read_csv(rain_path, index_col=0)
else:
    rows = {}
    for s in SITE_GEOM:
        t0 = time.time()
        r = rain_month.updateMask(land).reduceRegion(ee.Reducer.mean(), SITE_GEOM[s], 5000, maxPixels=1e9).getInfo()
        r["luas_darat_km2"] = ee.Image.pixelArea().updateMask(land).reduceRegion(
            ee.Reducer.sum(), SITE_GEOM[s], 100, maxPixels=1e10, tileScale=4).getInfo()["area"] / 1e6
        rows[SITE_NAME[s]] = r
        print(f"  {SITE_NAME[s]:24s} {r['luas_darat_km2']:7.0f} km² | hujan/tahun {sum(r[f'm{m:02d}'] for m in range(1, 13)):6.0f} mm"
              f" | {time.time() - t0:.0f} dtk")
    rain_tab = pd.DataFrame(rows).T
    rain_tab.to_csv(rain_path); upload(rain_path)

months = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
fig, ax = plt.subplots(figsize=(10, 4.5))
for s in SITE_GEOM:
    row = rain_tab.loc[SITE_NAME[s], [f"m{m:02d}" for m in range(1, 13)]].astype(float)
    style = dict(lw=3) if s in ("ujung_kulon", "alas_purwo") else dict(lw=1.2, alpha=.6)
    ax.plot(months, row.values, marker="o", label=SITE_NAME[s], **style)
ax.axhline(100, color="k", ls="--", lw=1); ax.text(0, 105, "batas bulan kering (100 mm)", fontsize=9)
ax.set_ylabel("Curah hujan rata-rata (mm/bulan)"); ax.set_title("Klimatologi curah hujan 2016–2025 (CHIRPS)")
ax.grid(alpha=.3); ax.legend(ncol=2, fontsize=9); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/grafik_hujan_bulanan.png", dpi=150); plt.show()
sync_to_drive(OUT_DIR)

# %% [markdown]
# **Interpretasi hasil (run Kaggle 03/12/2026).**
# - **Semenanjung Ujung Kulon** menerima ± 3.200 mm hujan per tahun dan **tidak punya satu bulan pun di bawah 100 mm**;
#   bulan terkeringnya masih ± 128 mm. Artinya air dan kubangan tersedia sepanjang tahun.
# - **Alas Purwo** hanya ± 1.900 mm per tahun (± 60% dari Ujung Kulon) dan punya **3 bulan kering (Juli–September)**,
#   dengan Agustus hanya ± 32 mm. Garis Alas Purwo turun jauh di bawah garis putus-putus 100 mm di pertengahan tahun.
# - Meru Betiri dan Baluran pola musimnya mirip Alas Purwo (4–5 bulan kering), sedangkan Honje, Cikepuh, dan Halimun-Salak
#   basah sepanjang tahun seperti Ujung Kulon.
# - Luas daratan Alas Purwo (± 436 km²) justru lebih besar dari semenanjung (± 279 km²), jadi dari segi luas
#   Alas Purwo tidak kalah.
#
# Catatan: CHIRPS berresolusi ± 5 km sehingga angka ini rata-rata kawasan; kondisi mikro (mata air, rawa) tidak terlihat.

# %% [markdown]
# ---
# ## Bagian 6 — Pengumpulan Patch (Earth Engine → Google Drive)
# **Penjelasan.** Model butuh contoh: patch dari semenanjung (positif), patch dari tempat lain di Jawa (negatif),
# patch tanpa label untuk *pretraining*, dan patch dari tiap lokasi uji. Setiap permintaan ke Earth Engine mengambil
# **ubin 256 × 256 piksel (8 × 8 patch)** sekaligus, karena Earth Engine memang menghitung per ubin 256 piksel; meminta
# patch satu per satu ternyata hampir 64× lebih lambat (lihat log, Eror 6). Negatif diambil separuh dari hutan lebat
# dan separuh dari lahan lain, supaya model tidak sekadar belajar "hutan = badak" tetapi harus mengenali ciri
# semenanjung yang lebih spesifik. Hasil run: 295 patch positif, ± 2.400 negatif, ± 2.500 tanpa label, dan
# 84–932 patch per lokasi uji.
#
# *Cukup dijalankan sekali.* Kelompok yang sudah tersimpan akan dilewati.
#
# | Kelompok | Isi | Dipakai untuk |
# |---|---|---|
# | `pos` | semua sel grid ≈1 km di Semenanjung Ujung Kulon | label 1 |
# | `neg` | ±60 ubin acak 7,7 km di Jawa (separuh berpusat di hutan lebat), maks. 40 patch per ubin | label 0 |
# | `unlab` | ±60 ubin acak lain di Jawa, maks. 50 patch per ubin | pretraining MAE |
# | `site_*` | semua sel di tiap lokasi uji | peta kemiripan |

# %%
def cell_of(lon, lat):
    return math.floor(lon / CELL), math.floor(lat / CELL)

def cells_in(geom):
    """Sel grid yang pusatnya jatuh di dalam geometri & daratan (dicek sekali di resolusi sel)."""
    xs, ys = zip(*ee.List(geom.bounds(ee.ErrorMargin(100)).coordinates().get(0)).getInfo())
    i0, i1 = math.floor(min(xs) / CELL), math.ceil(max(xs) / CELL)
    j0, j1 = math.floor(min(ys) / CELL), math.ceil(max(ys) / CELL)
    req = {"expression": paint(geom).And(land).rename("m"), "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": i1 - i0, "height": j1 - j0},
                    "affineTransform": {"scaleX": CELL, "shearX": 0, "translateX": i0 * CELL,
                                        "shearY": 0, "scaleY": -CELL, "translateY": j1 * CELL}, "crsCode": "EPSG:4326"}}
    m = ee.data.computePixels(req)["m"]
    return [(i0 + c, j1 - 1 - r) for r, c in zip(*np.nonzero(m))]

def _sample(region, cls_img, class_points, seed, depth=0):
    """stratifiedSample; kalau wilayah terlalu besar, dipecah 2×2 secara rekursif."""
    try:
        pts = cls_img.stratifiedSample(numPoints=0, classBand="cls", region=region, scale=300, seed=seed + depth,
                                       classValues=[0, 1], classPoints=class_points, geometries=True, tileScale=16)
        return pts.getInfo()["features"]
    except Exception as e:
        if depth >= 2:
            print("  sampling gagal:", str(e)[:100]); return []
        print(f"  wilayah terlalu besar → dipecah (level {depth + 1})")
        xs, ys = zip(*ee.List(region.bounds(ee.ErrorMargin(100)).coordinates().get(0)).getInfo())
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        sub, feats = [max(1, math.ceil(n / 4)) for n in class_points], []
        for a, c in [(x0, xm), (xm, x1)]:
            for d, f in [(y0, ym), (ym, y1)]:
                r = ee.Geometry.Rectangle([a, d, c, f]).intersection(region, ee.ErrorMargin(100))
                feats += _sample(r, cls_img, sub, seed, depth + 1)
        return feats

def java_cells(n, seed, exclude=()):
    cls = forest24.gte(60).rename("cls").updateMask(land)
    cells = {cell_of(*f["geometry"]["coordinates"]) for f in _sample(JAVA_TRAIN, cls, [n // 2 + 50, n // 2 + 50], seed)}
    exclude = set(exclude)
    cells = [c for c in cells if c not in exclude]
    random.Random(seed).shuffle(cells)
    return cells

def fetch_block(i0, j0, n, region_img, depth=0):
    """Ambil blok n×n sel (n·32 piksel per sisi) dalam satu computePixels.
    Earth Engine menghitung per ubin 256 piksel, jadi meminta 1 patch 32×32 hampir sama mahalnya dengan 64 patch.
    Kalau gagal (memori/waktu), blok dipecah 4 dan disambung lagi."""
    px = n * PATCH
    req = {"expression": ee.Image.cat([ENV_FETCH, land.toFloat(), region_img.rename("inside").toFloat()]),
           "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": px, "height": px},
                    "affineTransform": {"scaleX": RES_DEG, "shearX": 0, "translateX": i0 * CELL,
                                        "shearY": 0, "scaleY": -RES_DEG, "translateY": (j0 + n) * CELL},
                    "crsCode": "EPSG:4326"}}
    for attempt in range(3):
        try:
            a = ee.data.computePixels(req)
            return {b: np.asarray(a[b], dtype=np.float32) for b in BANDS + ["land", "inside"]}
        except Exception as e:
            last = e; time.sleep(2 ** attempt)
    if n == 1:
        raise last
    h = n // 2
    print(f"  blok {n}×{n} sel gagal ({str(last)[:60]}) → dipecah")
    q = {(dx, dy): fetch_block(i0 + dx * h, j0 + dy * h, h, region_img, depth + 1) for dx in (0, 1) for dy in (0, 1)}
    return {b: np.block([[q[(0, 1)][b], q[(1, 1)][b]], [q[(0, 0)][b], q[(1, 0)][b]]]) for b in q[(0, 0)]}

def to_record(a, r, c, cell):
    sl = (slice(r * PATCH, (r + 1) * PATCH), slice(c * PATCH, (c + 1) * PATCH))
    raw = np.stack([a[b][sl] for b in BANDS])
    x = np.where(raw <= -9998, MISSING, np.clip(np.round(raw * SCALE[:, None, None]), -32000, 32000))
    return {"x": x.astype(np.int16), "land": a["land"][sl].astype(np.uint8), "inside": a["inside"][sl].astype(np.uint8),
            "cell": np.array(cell, dtype=np.int32)}

def collect(group, cells=None, region_geom=None, min_frac=0.5, tiles=None, per_tile=None, limit=None):
    """cells: sel tertentu yang diinginkan (dikelompokkan per ubin); tiles: ubin utuh (semua sel daratan dipakai,
    maksimal per_tile sel per ubin). region_geom: patch harus ≥ min_frac di dalam wilayah ini & daratan."""
    if glob.glob(f"{DATA_DIR}/{group}_*.npz"):
        print(group, "sudah ada → dilewati"); return
    region_img = ee.Image(1) if region_geom is None else paint(region_geom)
    want = {}
    if cells is not None:
        for i, j in cells:
            want.setdefault((i // TILE, j // TILE), set()).add((i, j))
    else:
        want = {t: None for t in tiles}
    recs, t0 = [], time.time()
    print(f"{group}: {len(want)} ubin 256×256 akan diambil")
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fetch_block, ti * TILE, tj * TILE, TILE, region_img): (ti, tj) for ti, tj in want}
        for n, fut in enumerate(as_completed(futs), 1):
            ti, tj = futs[fut]
            try:
                a = fut.result()
            except Exception as e:
                print("  ubin gagal:", (ti, tj), str(e)[:100]); continue
            got = []
            for r in range(TILE):
                for c in range(TILE):
                    cell = (ti * TILE + c, tj * TILE + TILE - 1 - r)
                    if want[(ti, tj)] is not None and cell not in want[(ti, tj)]:
                        continue
                    rec = to_record(a, r, c, cell)
                    if (rec["land"] * rec["inside"]).mean() >= min_frac:
                        got.append(rec)
            if per_tile and len(got) > per_tile:
                got = random.Random(SEED + ti * 7919 + tj).sample(got, per_tile)
            recs += got
            if n % 10 == 0 or n == len(want):
                print(f"  {group}: {n}/{len(want)} ubin, {len(recs)} patch ({time.time() - t0:.0f} dtk)")
    if not recs:
        raise RuntimeError(f"{group}: tidak ada patch yang lolos filter — cek wilayah/geometri.")
    recs.sort(key=lambda r: tuple(r["cell"]))
    if limit and len(recs) > limit:
        random.Random(SEED).shuffle(recs); recs = sorted(recs[:limit], key=lambda r: tuple(r["cell"]))
    for k in range(0, len(recs), SHARD):
        path = f"{DATA_DIR}/{group}_{k // SHARD:02d}.npz"
        np.savez_compressed(path, **{key: np.stack([r[key] for r in recs[k:k + SHARD]]) for key in recs[0]})
        upload(path)
    print(f"{group}: {len(recs)} patch tersimpan ({time.time() - t0:.0f} dtk)")

def java_tiles(n, seed, exclude=()):
    """Ubin acak di Jawa (di luar lokasi studi), separuh berpusat di hutan lebat, separuh di lahan lain."""
    tiles = []
    for c in java_cells(n * 3, seed):
        t = (c[0] // TILE, c[1] // TILE)
        if t not in tiles and t not in exclude:
            tiles.append(t)
    return tiles[:n]

# %% [markdown]
# ### 6.1 Patch positif — Semenanjung Ujung Kulon

# %%
collect("pos", cells=cells_in(SITE_GEOM["ujung_kulon"]), region_geom=SITE_GEOM["ujung_kulon"])

# %% [markdown]
# ### 6.2 Patch negatif & tanpa label — daratan Jawa di luar lokasi studi

# %%
if not glob.glob(f"{DATA_DIR}/neg_*.npz") or not glob.glob(f"{DATA_DIR}/unlab_*.npz"):
    neg_tiles = java_tiles(N_NEG // 40, seed=SEED)                         # ±60 ubin × maks. 40 patch
    collect("neg", tiles=neg_tiles, region_geom=JAVA_TRAIN, per_tile=40, limit=N_NEG)
    collect("unlab", tiles=java_tiles(N_UNLAB // 50, seed=SEED + 100, exclude=set(neg_tiles)),
            region_geom=JAVA_TRAIN, per_tile=50, limit=N_UNLAB)

# %% [markdown]
# ### 6.3 Patch lokasi uji

# %%
for s in TEST_SITES:
    collect(f"site_{s}", cells=cells_in(SITE_GEOM[s]), region_geom=SITE_GEOM[s])
for f in sorted(os.listdir(DATA_DIR)):
    print(f"{f:28s} {os.path.getsize(f'{DATA_DIR}/{f}') / 1e6:7.1f} MB")

# %% [markdown]
# ---
# ## Bagian 7 — Memuat Dataset & EDA
# **Penjelasan.** Semua file `.npz` dari Drive dimuat ke memori. Persentase "kosong" menunjukkan berapa piksel yang tidak
# punya nilai (laut, awan permanen); nilainya harus kecil. EDA (*exploratory data analysis*) memberi gambaran kasar sebelum
# model dilatih: contoh patch dalam warna asli dan NDVI, lalu histogram enam faktor kunci untuk Ujung Kulon, Alas Purwo,
# dan negatif Jawa. Kalau histogram Alas Purwo bertumpuk dengan Ujung Kulon pada suatu faktor, faktor itu mirip;
# kalau terpisah jauh, faktor itu pembeda.

# %%
def load_group(group):
    files = sorted(glob.glob(f"{DATA_DIR}/{group}_*.npz"))
    if not files:
        raise FileNotFoundError(f"Belum ada data {group} — jalankan Bagian 6 dulu.")
    parts = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

pos, neg, unlab = load_group("pos"), load_group("neg"), load_group("unlab")
sites = {s: load_group(f"site_{s}") for s in TEST_SITES}
sites["ujung_kulon"] = pos
for name, d in [("pos", pos), ("neg", neg), ("unlab", unlab)] + [(f"site_{s}", sites[s]) for s in TEST_SITES]:
    print(f"{name:20s} x {d['x'].shape}  kosong {100 * (d['x'] == MISSING).mean():.2f}%")

# %%
def to_float(x, ch=None):
    """int16 tersimpan → nilai fisik (float, NaN = kosong). x: (n, C, H, W); ch = daftar kanal kalau x berisi sebagian kanal."""
    sc = SCALE if ch is None else SCALE[ch]
    return np.where(x == MISSING, np.nan, x.astype(np.float32) / sc[None, :, None, None])

def rgb(x, lo=0, hi=1500):
    v = to_float(x[None, [2, 1, 0]], ch=[2, 1, 0])[0]
    return np.nan_to_num(np.clip((v - lo) / (hi - lo), 0, 1)).transpose(1, 2, 0)

fig, ax = plt.subplots(3, 6, figsize=(16, 8.5))
for r, (name, d) in enumerate([("Ujung Kulon", pos), ("Alas Purwo", sites["alas_purwo"]), ("Jawa (negatif)", neg)]):
    idx = np.random.default_rng(r).choice(len(d["x"]), 3, replace=False)
    for c, i in enumerate(idx):
        ax[r, 2 * c].imshow(rgb(d["x"][i])); ax[r, 2 * c].set_title(f"{name} — RGB", fontsize=9)
        nd = BANDS.index("ndvi_kemarau")
        ax[r, 2 * c + 1].imshow(to_float(d["x"][i:i + 1, [nd]], ch=[nd])[0, 0], vmin=-.2, vmax=.9, cmap="YlGn")
        ax[r, 2 * c + 1].set_title("NDVI kemarau", fontsize=9)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/eda_contoh_patch.png", dpi=110); plt.show()

# %%
def patch_means(d):
    return np.nanmean(to_float(d["x"]), axis=(2, 3))

key = ["hujan_tahunan", "bulan_kering", "suhu", "elevasi", "hutan_2024", "ndvi_kemarau"]
fig, ax = plt.subplots(1, len(key), figsize=(20, 3.8))
groups = [("Ujung Kulon", pos), ("Alas Purwo", sites["alas_purwo"]), ("Jawa (negatif)", neg)]
means = {n: patch_means(d) for n, d in groups}
for a, k in zip(ax, key):
    a.hist([means[n][:, BANDS.index(k)] for n, _ in groups], bins=25, density=True, label=[n for n, _ in groups],
           histtype="stepfilled", alpha=.45)
    a.set_title(k)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT_DIR}/eda_sebaran_faktor.png", dpi=130); plt.show()

# %% [markdown]
# ### 7.1 Tabel perbandingan lingkungan antar lokasi
# Rata-rata seluruh patch daratan tiap lokasi (resolusi 30 m), digabung dengan curah hujan bulanan & luas dari Bagian 5.

# %%
cols = ["hujan_tahunan", "bulan_kering", "hujan_min_bulanan", "suhu", "elevasi", "lereng", "hutan_2024",
        "ndvi_kemarau", "ndvi_hujan", "air_permukaan", "jarak_sungai", "wc_pohon", "wc_semak", "wc_rumput",
        "wc_lahan_tani", "wc_bangunan", "wc_mangrove"]
site_tab = pd.DataFrame({SITE_NAME[s]: dict(zip(BANDS, np.nanmean(patch_means(sites[s]), 0))) for s in SITE_GEOM}).T[cols]
for c in [c for c in cols if c.startswith("wc_")]:
    site_tab[c] *= 100                                    # fraksi piksel → persen luas
site_tab.insert(0, "patch_1km2", [len(sites[s]["x"]) for s in SITE_GEOM])
site_tab.insert(0, "luas_darat_km2", rain_tab.loc[site_tab.index, "luas_darat_km2"].astype(float).values)
site_tab.to_csv(f"{OUT_DIR}/tabel_lokasi.csv")
display(site_tab.round(2))

# %% [markdown]
# **Interpretasi tabel lokasi (run 03/12/2026).**
#
# | Faktor | Ujung Kulon | Alas Purwo | Arti |
# |---|---|---|---|
# | Tutupan pohon 2024 | 90% | 81% | Alas Purwo masih berhutan lebat, sedikit lebih terbuka |
# | NDVI kemarau / hujan | 0,79 / 0,79 | 0,78 / 0,83 | Kehijauan rata-rata hampir sama; Alas Purwo lebih "musiman" |
# | Elevasi rata-rata | 66 m | 153 m | Keduanya dataran rendah |
# | Suhu rata-rata | 26,8 °C | 26,2 °C | Hampir sama |
# | Jarak ke sungai | ± 0,9 km | ± 1,5 km | Sumber air permukaan di Alas Purwo lebih jauh |
# | Padang rumput (WorldCover) | 0,3% | 0,2% | Savana Sadengan ada, tetapi kecil dibanding luas kawasan |
#
# Kesimpulan sementara: **struktur hutan Alas Purwo mirip**, tetapi **air** (hujan dan sungai) lebih sedikit.
# Baluran paling berbeda: tutupan pohon hanya 29%, padang rumput 5%, lahan tani 13%.

# %% [markdown]
# ---
# ## Bagian 8 — Preprocessing
# 1. **Normalisasi:** standardisasi per kanal (mean/std dari data training), dipotong ±4σ lalu dibagi 4; piksel kosong → 0.
# 2. **Split spasial:** blok 0,05° (±5,5 km) untuk positif dan per ubin 7,7 km untuk negatif → train/val,
#    supaya patch bertetangga tidak bocor ke validasi.
# 3. **Augmentasi:** flip horizontal/vertikal dan rotasi 90° (peta lingkungan tidak punya arah "atas").
#
# **Penjelasan.** Ke-24 kanal punya satuan berbeda (mm hujan ribuan, NDVI 0–1, persen 0–100). Tanpa normalisasi, kanal
# bernilai besar akan mendominasi. Setelah standardisasi, setiap kanal kira-kira berada di rentang −1 sampai 1.
# Split spasial penting karena patch yang bersebelahan hampir identik: kalau satu masuk training dan tetangganya masuk
# validasi, skor validasi akan terlihat bagus padahal model hanya menghafal. Augmentasi memperbanyak variasi contoh
# tanpa data baru, sehingga model tidak bergantung pada arah orientasi patch.

# %%
def spatial_split(cells, val_every=5, block_deg=0.05):
    bx = np.floor(cells[:, 0] * CELL / block_deg).astype(np.int64)
    by = np.floor(cells[:, 1] * CELL / block_deg).astype(np.int64)
    is_val = (np.abs((bx * 73856093) ^ (by * 19349663)) % val_every) == 0
    return np.where(~is_val)[0], np.where(is_val)[0]

p_tr, p_va = spatial_split(pos["cell"])
n_tr, n_va = spatial_split(neg["cell"], block_deg=TILE * CELL)   # negatif: satu ubin utuh masuk train ATAU val
print(f"Positif: train {len(p_tr)} | val {len(p_va)}    Negatif: train {len(n_tr)} | val {len(n_va)}")

norm_path = f"{OUT_DIR}/norm_stats.npz"
if os.path.exists(norm_path):
    st = np.load(norm_path); ch_mean, ch_std = st["mean"], st["std"]
else:
    sample = to_float(np.concatenate([pos["x"][p_tr], neg["x"][n_tr], unlab["x"][:1000]]))
    ch_mean = np.nanmean(sample, axis=(0, 2, 3)).astype(np.float32)
    ch_std = (np.nanstd(sample, axis=(0, 2, 3)) + 1e-6).astype(np.float32)
    np.savez(norm_path, mean=ch_mean, std=ch_std); del sample

def normalize(x):
    z = (to_float(x) - ch_mean[None, :, None, None]) / ch_std[None, :, None, None]
    return np.nan_to_num(np.clip(z, -4, 4) / 4.0).astype(np.float16)

X = {"pos": normalize(pos["x"]), "neg": normalize(neg["x"]), "unlab": normalize(unlab["x"])}
XS = {s: (X["pos"] if s == "ujung_kulon" else normalize(sites[s]["x"])) for s in sites}
train_x = np.concatenate([X["pos"][p_tr], X["neg"][n_tr]]); train_y = np.r_[np.ones(len(p_tr)), np.zeros(len(n_tr))]
val_x = np.concatenate([X["pos"][p_va], X["neg"][n_va]]);   val_y = np.r_[np.ones(len(p_va)), np.zeros(len(n_va))]
mae_x = np.concatenate([X["unlab"], train_x])          # pretraining hanya memakai data non-validasi
print("Train", train_x.shape, "| Val", val_x.shape, "| MAE", mae_x.shape)
print("mean per kanal:", dict(zip(BANDS, ch_mean.round(1))))

# %%
class PatchSet(Dataset):
    def __init__(self, x, y=None, augment=False, drop=()):
        self.x, self.y, self.augment, self.drop = x, y, augment, list(drop)
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        x = self.x[i].astype(np.float32)
        if self.drop:
            x[self.drop] = 0.0                                 # kanal "dihapus" = nilai rata-rata
        if self.augment:
            if random.random() < 0.5: x = x[:, :, ::-1]
            if random.random() < 0.5: x = x[:, ::-1, :]
            x = np.rot90(x, random.randint(0, 3), axes=(1, 2))
        x = torch.from_numpy(np.ascontiguousarray(x))
        return x if self.y is None else (x, torch.tensor(self.y[i], dtype=torch.float32))

xb = PatchSet(train_x, train_y, augment=True)[0]
print("Contoh input:", tuple(xb[0].shape), xb[0].dtype, "| label:", float(xb[1]))

# %% [markdown]
# ---
# ## Bagian 9 — Arsitektur Model (ditulis dari nol)
# **Penjelasan singkat Vision Transformer (ViT):**
# 1. Patch 32 × 32 dipotong menjadi **64 token** berukuran 4 × 4 piksel (± 120 m × 120 m), mirip kata-kata dalam kalimat.
# 2. Tiap token diubah menjadi vektor 192 angka (*embedding*) dan diberi **posisi** supaya model tahu letaknya.
# 3. **Self-attention**: setiap token "melihat" semua token lain dan menimbang mana yang relevan, misalnya hubungan
#    antara sungai di satu sudut dan hutan di sudut lain. Ini yang membedakan ViT dari CNN yang hanya melihat tetangga dekat.
# 4. Token khusus **[CLS]** merangkum seluruh patch; dari token inilah skor habitat dihitung.
#
# **Masked Autoencoder (MAE)** adalah bagian generatif: 75% token ditutup, encoder hanya melihat 25% sisanya, lalu
# decoder kecil harus **menggambar ulang** bagian yang hilang. Untuk bisa melakukannya, encoder terpaksa memahami
# bagaimana hutan, sungai, pantai, dan iklim biasanya saling berhubungan di Jawa, tanpa perlu label sama sekali.
#
# ### 9.1 Multi-Head Self-Attention & blok Transformer
# Setiap token (potongan 4×4 piksel ≈ 120 m) melihat semua token lain dalam patch → konteks spasial seluruh 1 km².

# %%
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, heads, dropout=0.0):
        super().__init__()
        assert dim % heads == 0
        self.h, self.d = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None

    def forward(self, x):                                       # x: (B, N, dim)
        B, N, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, self.d).permute(2, 0, 3, 1, 4)   # 3 × (B, h, N, d)
        attn = (q @ k.transpose(-2, -1)) * (self.d ** -0.5)
        attn = attn.float().softmax(-1).to(v.dtype)
        self.last_attn = attn.detach()
        out = (self.drop(attn) @ v).transpose(1, 2).reshape(B, N, self.h * self.d)
        return self.proj(out)

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=2.0, dropout=0.0):
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(dim), MultiHeadSelfAttention(dim, heads, dropout)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(int(dim * mlp_ratio), dim))
    def forward(self, x):
        x = x + self.attn(self.n1(x))                           # pre-norm + residual
        return x + self.mlp(self.n2(x))

# %% [markdown]
# ### 9.2 Encoder ViT
# Patch 32×32×24 → 64 token (4×4 piksel) → embedding linear + positional embedding + token [CLS] → 6 blok Transformer.
# `ids_keep` dipakai MAE: encoder hanya melihat token yang tidak ditutup.

# %%
class PatchEmbed(nn.Module):
    def __init__(self, in_ch, p, dim):
        super().__init__()
        self.p = p
        self.lin = nn.Linear(in_ch * p * p, dim)
    def forward(self, x):                                       # (B, C, H, W) → (B, N, C·p·p) → (B, N, dim)
        return self.lin(patchify(x, self.p))

def patchify(x, p):
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, (H // p) * (W // p), C * p * p)

def unpatchify(t, p, C, H, W):
    B = t.shape[0]
    t = t.reshape(B, H // p, W // p, C, p, p).permute(0, 3, 1, 4, 2, 5)
    return t.reshape(B, C, H, W)

class ViTEncoder(nn.Module):
    def __init__(self, in_ch=N_CH, img=PATCH, p=4, dim=192, depth=6, heads=6, dropout=0.0):
        super().__init__()
        self.p, self.n = p, (img // p) ** 2
        self.embed = PatchEmbed(in_ch, p, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, self.n + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, ids_keep=None):
        t = self.embed(x) + self.pos[:, 1:]
        if ids_keep is not None:                                 # MAE: buang token yang ditutup
            t = torch.gather(t, 1, ids_keep[..., None].expand(-1, -1, t.shape[-1]))
        t = torch.cat([(self.cls + self.pos[:, :1]).expand(len(t), -1, -1), t], 1)
        for blk in self.blocks:
            t = blk(t)
        return self.norm(t)                                      # (B, 1 + N_terlihat, dim)

    def cls_attention(self):
        """Perhatian token [CLS] ke 64 token di blok terakhir (rata-rata semua head)."""
        a = self.blocks[-1].attn.last_attn                      # (B, h, N+1, N+1)
        return a[:, :, 0, 1:].float().mean(1)

# %% [markdown]
# ### 9.3 Masked Autoencoder (bagian generatif) & kepala klasifikasi

# %%
class MAE(nn.Module):
    def __init__(self, encoder, dec_dim=128, dec_depth=2, dec_heads=4, mask_ratio=0.75):
        super().__init__()
        self.enc, self.ratio = encoder, mask_ratio
        dim, n, p = encoder.norm.normalized_shape[0], encoder.n, encoder.p
        self.to_dec = nn.Linear(dim, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim)); nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.dec_pos = nn.Parameter(torch.zeros(1, n + 1, dec_dim)); nn.init.trunc_normal_(self.dec_pos, std=0.02)
        self.dec = nn.ModuleList([TransformerBlock(dec_dim, dec_heads) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.head = nn.Linear(dec_dim, N_CH * p * p)

    def random_mask(self, B, n, dev):
        keep = int(n * (1 - self.ratio))
        ids_shuffle = torch.rand(B, n, device=dev).argsort(1)
        ids_restore = ids_shuffle.argsort(1)
        mask = torch.ones(B, n, device=dev); mask[:, :keep] = 0
        return ids_shuffle[:, :keep], ids_restore, torch.gather(mask, 1, ids_restore)   # mask: 1 = ditutup

    def forward(self, x):
        B, n = len(x), self.enc.n
        ids_keep, ids_restore, mask = self.random_mask(B, n, x.device)
        lat = self.to_dec(self.enc(x, ids_keep))                 # (B, 1 + keep, dec_dim)
        fill = self.mask_token.expand(B, n - ids_keep.shape[1], -1)
        t = torch.cat([lat[:, 1:], fill], 1)
        t = torch.gather(t, 1, ids_restore[..., None].expand(-1, -1, t.shape[-1]))   # kembalikan urutan token
        t = torch.cat([lat[:, :1], t], 1) + self.dec_pos
        for blk in self.dec:
            t = blk(t)
        pred = self.head(self.dec_norm(t))[:, 1:]               # (B, N, C·p·p)
        return pred, mask

class ViTClassifier(nn.Module):
    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.enc = encoder
        dim = encoder.norm.normalized_shape[0]
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
    def forward(self, x):
        return self.head(self.enc(x)[:, 0]).squeeze(1)          # logit dari token [CLS]

# %% [markdown]
# ### 9.4 Uji bentuk tensor & jumlah parameter
# **Penjelasan.** Sebelum melatih, model diuji dengan data acak untuk memastikan bentuk keluaran benar: MAE harus
# memprediksi 64 token × (24 kanal × 16 piksel) dan menutup 48 dari 64 token, sedangkan klasifikasi mengeluarkan satu
# angka per sampel. Hasil run: encoder **1,87 juta parameter**, MAE total 2,22 juta. Model ini kecil dibanding ViT
# standar (± 86 juta), sesuai jumlah data yang hanya beberapa ribu patch.

# %%
enc_t = ViTEncoder().to(device)
x_t = torch.randn(4, N_CH, PATCH, PATCH, device=device)
pred_t, mask_t = MAE(enc_t).to(device)(x_t)
print("MAE: prediksi", tuple(pred_t.shape), "| mask", tuple(mask_t.shape), "| token ditutup per sampel", int(mask_t[0].sum()))
print("Klasifikasi: logit", tuple(ViTClassifier(enc_t).to(device)(x_t).shape))
assert torch.allclose(unpatchify(patchify(x_t, 4), 4, N_CH, PATCH, PATCH), x_t)
n_par = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
print(f"Parameter: encoder {n_par(enc_t):.2f} M | MAE total {n_par(MAE(ViTEncoder())):.2f} M")
del enc_t, x_t, pred_t, mask_t

# %% [markdown]
# ---
# ## Bagian 10 — Loss & Metrik
# - **Loss MAE:** MSE hanya pada token yang ditutup (model tidak diberi nilai untuk menyalin token yang terlihat).
# - **Loss klasifikasi:** BCE; ketidakseimbangan kelas (positif ±10%) diatasi dengan *sampler* seimbang per batch.
# - **Metrik:** ROC-AUC, PR-AUC (lebih jujur untuk kelas minoritas), F1 pada ambang 0,5.

# %%
def mae_loss(pred, x, mask, p=4):
    target = patchify(x, p)
    per_token = ((pred.float() - target.float()) ** 2).mean(-1)
    return (per_token * mask).sum() / mask.sum()

def cls_metrics(y, prob):
    return {"roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
            "f1@0.5": f1_score(y, prob >= 0.5), "positif_val": int(y.sum())}

@torch.no_grad()
def predict(model, x, batch=512, drop=()):
    model.eval(); out = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch].astype(np.float32))
        if drop:
            xb[:, list(drop)] = 0
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(model(xb.to(device)).float()).cpu().numpy())
    return np.concatenate(out)

def cosine_lr(opt, base_lrs, step, total, warmup):
    f = step / max(1, warmup) if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    for g, lr in zip(opt.param_groups, base_lrs):
        g["lr"] = lr * f

print("Loss & metrik siap.")

# %% [markdown]
# ---
# ## Bagian 11 — Pretraining Masked Autoencoder (Rekonstruksi)
# **Penjelasan.** MAE dilatih 150 epoch dengan ± 5.000 patch Jawa (tanpa label + data training). Learning rate naik
# perlahan selama 10 epoch pertama (*warmup*) lalu turun mengikuti kurva kosinus. Loss = rata-rata kuadrat selisih
# (MSE) antara nilai asli dan hasil rekonstruksi, **hanya pada token yang ditutup**. Checkpoint disimpan ke Drive,
# jadi kalau sel dijalankan ulang model langsung dimuat.

# %%
if QUICK:
    CFG = dict(mae_epochs=2, ft_epochs=2, batch=32, seeds=[42])
elif device.type == "cuda":
    CFG = dict(mae_epochs=150, ft_epochs=40, batch=128, seeds=[42, 7, 2026])
else:
    CFG = dict(mae_epochs=30, ft_epochs=15, batch=64, seeds=[42])
CFG.update(mae_lr=1e-3, mae_wd=0.05, warmup=10, ft_lr_head=1e-3, ft_lr_enc=2e-4, ft_lr_scratch=5e-4, ft_wd=0.05)
print(CFG)

def pretrain_mae(cfg):
    path = f"{OUT_DIR}/mae_encoder.pt"
    run_cfg = {k: cfg[k] for k in ("mae_epochs", "batch", "mae_lr")}
    if os.path.exists(path):
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck["cfg"] == run_cfg:
            print(f"MAE sudah dilatih ({ck['cfg']}) → dimuat dari checkpoint")
            mae = MAE(ViTEncoder()).to(device); mae.load_state_dict(ck["mae"]); return mae, ck["history"]
    torch.manual_seed(SEED)
    mae = MAE(ViTEncoder()).to(device)
    opt = torch.optim.AdamW(mae.parameters(), lr=cfg["mae_lr"], betas=(0.9, 0.95), weight_decay=cfg["mae_wd"])
    loader = DataLoader(PatchSet(mae_x, augment=True), batch_size=cfg["batch"], shuffle=True, drop_last=True, num_workers=2)
    val_t = torch.from_numpy(val_x[:512].astype(np.float32)).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    total, step, history = cfg["mae_epochs"] * len(loader), 0, []
    for ep in range(1, cfg["mae_epochs"] + 1):
        mae.train(); t0, agg = time.time(), 0.0
        for xb in loader:
            cosine_lr(opt, [cfg["mae_lr"]], step, total, cfg["warmup"] * len(loader)); step += 1
            xb = xb.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                pred, mask = mae(xb)
                loss = mae_loss(pred, xb, mask)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            agg += loss.item()
        mae.eval()
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            torch.manual_seed(0); pv, mv = mae(val_t); vloss = mae_loss(pv, val_t, mv).item()
        history.append({"epoch": ep, "loss_train": agg / len(loader), "loss_val": vloss, "detik": time.time() - t0})
        if ep % 10 == 0 or ep == 1 or ep == cfg["mae_epochs"]:
            print(f"[MAE] ep {ep:03d} | loss train {agg / len(loader):.4f} | loss val {vloss:.4f} | {time.time() - t0:.1f}s")
    torch.save({"mae": mae.state_dict(), "cfg": run_cfg, "history": history}, path)
    pd.DataFrame(history).to_csv(f"{OUT_DIR}/log_mae.csv", index=False); sync_to_drive(OUT_DIR)
    return mae, history

mae, hist_mae = pretrain_mae(CFG)
h = pd.DataFrame(hist_mae)
plt.figure(figsize=(7, 4)); plt.plot(h.epoch, h.loss_train, label="train"); plt.plot(h.epoch, h.loss_val, label="validasi")
plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("MSE token tertutup"); plt.title("Pretraining MAE"); plt.grid(alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/grafik_mae_loss.png", dpi=150); plt.show()

# %%
@torch.no_grad()
def show_reconstruction(n=4, fname="mae_rekonstruksi.png"):
    mae.eval(); torch.manual_seed(1)
    xb = torch.from_numpy(val_x[np.r_[np.where(val_y == 1)[0][:2], np.where(val_y == 0)[0][:n - 2]]].astype(np.float32)).to(device)
    pred, mask = mae(xb)
    m = unpatchify(mask[..., None].expand(-1, -1, N_CH * 16), 4, N_CH, PATCH, PATCH)
    masked = xb * (1 - m)
    recon = xb * (1 - m) + unpatchify(pred.float(), 4, N_CH, PATCH, PATCH) * m   # token terlihat + hasil isian model
    def to_rgb(t):
        v = t[[2, 1, 0]].cpu().numpy() * 4 * ch_std[[2, 1, 0], None, None] + ch_mean[[2, 1, 0], None, None]
        return np.clip(v / 1500, 0, 1).transpose(1, 2, 0)
    nd = BANDS.index("ndvi_kemarau")
    fig, ax = plt.subplots(n, 4, figsize=(11, 2.8 * n))
    for r in range(n):
        for c, (im, t) in enumerate([(to_rgb(xb[r]), "Asli (RGB)"), (to_rgb(masked[r]), "75% ditutup"),
                                     (to_rgb(recon[r]), "Rekonstruksi MAE"), (recon[r, nd].cpu().numpy(), "Rekonstruksi NDVI")]):
            ax[r, c].imshow(im, cmap="YlGn" if c == 3 else None); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(t)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/{fname}", dpi=130); plt.show()

show_reconstruction()

# %% [markdown]
# **Interpretasi hasil MAE (run 03/12/2026).**
# - Loss validasi turun cepat dari 0,105 ke ± 0,019 dalam 10 epoch, lalu mencapai titik terendah **± 0,0154 sekitar
#   epoch 56–60**. Setelah itu loss validasi naik sedikit ke 0,0169 sementara loss train terus turun ke 0,0109.
#   Ini tanda **overfitting ringan**: model mulai menghafal data training. Dampaknya kecil, tetapi lain kali
#   pretraining cukup ± 60 epoch atau memakai *early stopping*.
# - Pada gambar rekonstruksi, kolom ketiga (hasil MAE) mampu mengisi garis pantai, tepi hutan, dan pola NDVI yang
#   ditutup dengan bentuk yang masuk akal, walaupun lebih halus/kabur dari aslinya. Kabur itu wajar karena model
#   memprediksi rata-rata yang paling mungkin.

# %% [markdown]
# ---
# ## Bagian 12 — Fine-tuning Klasifikasi Habitat
# | Eksperimen | Encoder | Kanal | Tujuan |
# |---|---|---|---|
# | **A** | ViT acak (tanpa pretraining) | semua | baseline ViT |
# | **B** | ViT hasil pretraining MAE | semua | apakah pretraining generatif membantu? |
# | **C** | regresi logistik pada rata-rata kanal | semua | baseline non-deep-learning |
# | **D** | ViT hasil pretraining MAE | **tanpa iklim** | kemiripan struktur bentang alam saja |
#
# Tiap eksperimen ViT diulang dengan beberapa *seed* (GPU: 3) untuk melihat variasi hasil.
#
# **Penjelasan.** *Fine-tuning* menambahkan satu lapisan linear di atas token [CLS] dan melatih seluruh model untuk menjawab
# "apakah patch ini dari Semenanjung Ujung Kulon?". Karena positif hanya ± 10% data, setiap batch disusun 50:50 positif
# dan negatif. Encoder hasil MAE diberi learning rate lebih kecil (2e-4) dari kepala klasifikasi (1e-3) supaya
# pengetahuan dari pretraining tidak cepat terhapus. Model terbaik dipilih dari PR-AUC validasi tertinggi.
# Eksperimen D menghapus 4 kanal iklim (diisi 0 = nilai rata-rata) untuk melihat apakah lokasi uji mirip
# **jika iklim diabaikan**.

# %%
def finetune(name, init, seed, drop=(), cfg=CFG):
    path = f"{OUT_DIR}/best_{name}_s{seed}.pt"
    if os.path.exists(path):
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck["cfg"] == cfg:
            model = ViTClassifier(ViTEncoder()).to(device); model.load_state_dict(ck["model"])
            print(f"[{name} s{seed}] dimuat dari checkpoint (epoch {ck['epoch']})"); return model, ck["history"]
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    enc = ViTEncoder(dropout=0.1)
    if init is not None:
        enc.load_state_dict(init.state_dict())
    model = ViTClassifier(enc).to(device)
    if init is None:
        groups, base = [{"params": model.parameters()}], [cfg["ft_lr_scratch"]]
    else:
        groups = [{"params": model.enc.parameters()}, {"params": model.head.parameters()}]
        base = [cfg["ft_lr_enc"], cfg["ft_lr_head"]]
    opt = torch.optim.AdamW(groups, lr=base[0], weight_decay=cfg["ft_wd"])
    w = np.where(train_y == 1, 0.5 / train_y.sum(), 0.5 / (1 - train_y).sum())          # batch seimbang 50:50
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(train_y), replacement=True)
    loader = DataLoader(PatchSet(train_x, train_y, augment=True, drop=drop), batch_size=min(cfg["batch"], 64),
                        sampler=sampler, drop_last=True, num_workers=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    total, step, best, history = cfg["ft_epochs"] * len(loader), 0, -1.0, []
    for ep in range(1, cfg["ft_epochs"] + 1):
        model.train(); agg = 0.0
        for xb, yb in loader:
            cosine_lr(opt, base, step, total, 3 * len(loader)); step += 1
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(xb).float(), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            agg += loss.item()
        m = cls_metrics(val_y, predict(model, val_x, drop=drop))
        history.append({"epoch": ep, "loss_train": agg / len(loader), **m})
        if m["pr_auc"] > best:
            best = m["pr_auc"]
            torch.save({"model": model.state_dict(), "epoch": ep, "cfg": cfg, "history": history}, path)
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"]); ck["history"] = history
    torch.save(ck, path)
    pd.DataFrame(history).to_csv(f"{OUT_DIR}/log_{name}_s{seed}.csv", index=False)
    print(f"[{name} s{seed}] terbaik epoch {ck['epoch']} | val PR-AUC {best:.3f} | ROC-AUC {history[ck['epoch'] - 1]['roc_auc']:.3f}")
    return model, history

models, hists = {}, {}
for seed in CFG["seeds"]:
    for name, init, drop in [("A_scratch", None, ()), ("B_mae", mae.enc, ()), ("D_mae_tanpa_iklim", mae.enc, CLIMATE)]:
        models[(name, seed)], hists[(name, seed)] = finetune(name, init, seed, drop)
    sync_to_drive(OUT_DIR)

# %%
def feat_stats(x):
    x = x.astype(np.float32)
    return np.concatenate([x.mean((2, 3)), x.std((2, 3))], 1)

logreg = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0).fit(feat_stats(train_x), train_y)
prob_C = logreg.predict_proba(feat_stats(val_x))[:, 1]
print("C (regresi logistik):", {k: round(float(v), 3) for k, v in cls_metrics(val_y, prob_C).items()})

# %%
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
colors = {"A_scratch": "tab:gray", "B_mae": "tab:green", "D_mae_tanpa_iklim": "tab:orange"}
for (name, seed), hh in hists.items():
    h = pd.DataFrame(hh); lab = name if seed == CFG["seeds"][0] else None
    ax[0].plot(h.epoch, h.loss_train, color=colors[name], alpha=.7, label=lab)
    ax[1].plot(h.epoch, h.pr_auc, color=colors[name], alpha=.7, label=lab)
    ax[2].plot(h.epoch, h.roc_auc, color=colors[name], alpha=.7, label=lab)
for a, t in zip(ax, ["Loss BCE train", "PR-AUC validasi", "ROC-AUC validasi"]):
    a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=.3); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/grafik_finetune.png", dpi=150); plt.show()

# %% [markdown]
# **Interpretasi grafik fine-tuning (run 03/12/2026).** Loss BCE semua model turun ke hampir 0 dalam ± 5 epoch dan
# PR-AUC/ROC-AUC validasi langsung 1,0 (hanya model A sempat turun ke 0,6 di epoch 2). Model belajar terlalu cepat,
# artinya tugas membedakan semenanjung dari bagian Jawa lain **terlalu mudah**. Ini dibahas di Bagian 13.

# %% [markdown]
# ---
# ## Bagian 13 — Evaluasi Validasi Spasial

# %%
rows = []
for name, drop in [("A_scratch", ()), ("B_mae", ()), ("D_mae_tanpa_iklim", CLIMATE)]:
    ms = [cls_metrics(val_y, predict(models[(name, s)], val_x, drop=drop)) for s in CFG["seeds"]]
    rows.append({"model": name, **{f"{k}_mean": np.mean([m[k] for m in ms]) for k in ("roc_auc", "pr_auc", "f1@0.5")},
                 **{f"{k}_std": np.std([m[k] for m in ms]) for k in ("roc_auc", "pr_auc", "f1@0.5")}})
mC = cls_metrics(val_y, prob_C)
rows.append({"model": "C_regresi_logistik", "roc_auc_mean": mC["roc_auc"], "pr_auc_mean": mC["pr_auc"], "f1@0.5_mean": mC["f1@0.5"]})
tab_val = pd.DataFrame(rows).set_index("model")
tab_val.to_csv(f"{OUT_DIR}/tabel_validasi.csv"); display(tab_val.round(3))
print(f"Validasi: {int(val_y.sum())} patch positif, {int((1 - val_y).sum())} negatif. PR-AUC acak = {val_y.mean():.3f}")

# %% [markdown]
# **Interpretasi (run 03/12/2026).** Semua model, bahkan regresi logistik sederhana (C), mendapat ROC-AUC dan PR-AUC 1,0
# pada validasi spasial (28 patch positif). Ini **bukan** bukti model hebat; artinya semenanjung punya kombinasi ciri yang
# sangat khas (hujan sepanjang tahun, dataran rendah, hutan rapat di pesisir) sehingga mudah dibedakan dari sisa Jawa.
# Karena metrik validasi jenuh, perbandingan antar model dilakukan di lokasi uji (Bagian 14.1).

# %% [markdown]
# ---
# ## Bagian 14 — Peta Kemiripan Habitat per Lokasi
# Skor tiap patch = rata-rata probabilitas dari semua *seed*. **Skor tinggi = lingkungan mirip Semenanjung Ujung Kulon**.
# Untuk Ujung Kulon sendiri sebagian patch adalah data training, jadi skornya hanya sebagai pembanding (*in-sample*).

# %%
def ensemble(name, x, drop=()):
    return np.mean([predict(models[(name, s)], x, drop=drop) for s in CFG["seeds"]], 0)

score = {s: {"B": ensemble("B_mae", XS[s]), "D": ensemble("D_mae_tanpa_iklim", XS[s], CLIMATE)} for s in sites}
rows = []
for s in SITE_GEOM:
    rows.append({"lokasi": SITE_NAME[s], "patch (≈km²)": len(XS[s]),
                 "skor_rata2_B": score[s]["B"].mean(), "persen_patch_mirip_B (skor≥0.5)": 100 * (score[s]["B"] >= 0.5).mean(),
                 "skor_rata2_D_tanpa_iklim": score[s]["D"].mean(),
                 "persen_patch_mirip_D": 100 * (score[s]["D"] >= 0.5).mean()})
tab_site = pd.DataFrame(rows).set_index("lokasi")
tab_site.to_csv(f"{OUT_DIR}/tabel_skor_lokasi.csv"); display(tab_site.round(3))

# %%
def score_map(cells, val):
    i, j = cells[:, 0], cells[:, 1]
    grid = np.full((j.max() - j.min() + 1, i.max() - i.min() + 1), np.nan)
    grid[j.max() - j, i - i.min()] = val
    return grid, [i.min() * CELL, (i.max() + 1) * CELL, j.min() * CELL, (j.max() + 1) * CELL]

order = list(SITE_GEOM)
fig, ax = plt.subplots(2, len(order), figsize=(3.3 * len(order), 6.8))
for c, s in enumerate(order):
    for r, k in enumerate(["B", "D"]):
        g, ext = score_map(sites[s]["cell"], score[s][k])
        im = ax[r, c].imshow(g, extent=ext, vmin=0, vmax=1, cmap="RdYlGn")
        ax[r, c].set_title(f"{SITE_NAME[s]}\n{'B (semua kanal)' if k == 'B' else 'D (tanpa iklim)'}: {score[s][k].mean():.2f}", fontsize=9)
        ax[r, c].tick_params(labelsize=6)
fig.colorbar(im, ax=ax, shrink=.6, label="skor kemiripan dengan habitat badak")
plt.savefig(f"{OUT_DIR}/peta_kemiripan_lokasi.png", dpi=140, bbox_inches="tight"); plt.show()

# %% [markdown]
# **Cara membaca peta:** setiap kotak kecil = 1 km². Hijau = mirip semenanjung, merah = tidak mirip.
# Baris atas memakai semua kanal (B), baris bawah tanpa iklim (D).
#
# **Interpretasi (run 03/12/2026).** Gunung Honje hampir seluruhnya hijau (89% patch ≥ 0,5). Alas Purwo bercampur:
# 35% patch mirip pada model B dan naik menjadi 66% pada model D. Jadi ketika iklim diabaikan, sebagian besar hutan
# Alas Purwo terlihat mirip Ujung Kulon; **iklim keringlah yang menurunkan skornya**. Meru Betiri juga naik dari
# 0% ke 34% tanpa iklim, sedangkan Halimun-Salak tetap merah di kedua model karena perbedaannya ada pada elevasi dan suhu.

# %% [markdown]
# ### 14.1 Apakah pretraining MAE mengubah hasil? (A vs B vs D di lokasi uji)
# Validasi jenuh (semua model ≈ 1,0) karena memisahkan Semenanjung Ujung Kulon dari bagian Jawa lain terlalu mudah.
# Jadi perbandingan dilihat dari skor rata-rata di lokasi uji dan **seberapa stabil skor itu antar seed**
# (simpangan baku kecil = model lebih konsisten).

# %%
rows = []
for s in SITE_GEOM:
    for name, drop in [("A_scratch", ()), ("B_mae", ()), ("D_mae_tanpa_iklim", CLIMATE)]:
        per_seed = np.array([predict(models[(name, sd)], XS[s], drop=drop).mean() for sd in CFG["seeds"]])
        rows.append({"lokasi": SITE_NAME[s], "model": name, "skor": per_seed.mean(), "std_seed": per_seed.std()})
tab_ab = pd.DataFrame(rows)
tab_ab.to_csv(f"{OUT_DIR}/tabel_A_B_D_lokasi.csv", index=False)
display(tab_ab.pivot(index="lokasi", columns="model", values=["skor", "std_seed"]).loc[[SITE_NAME[s] for s in SITE_GEOM]].round(3))

fig, ax = plt.subplots(figsize=(11, 4)); w = 0.27; xx = np.arange(len(SITE_GEOM))
for k, (name, col) in enumerate([("A_scratch", "tab:gray"), ("B_mae", "tab:green"), ("D_mae_tanpa_iklim", "tab:orange")]):
    t = tab_ab[tab_ab.model == name].set_index("lokasi").loc[[SITE_NAME[s] for s in SITE_GEOM]]
    ax.bar(xx + (k - 1) * w, t.skor, w, yerr=t.std_seed, capsize=3, color=col, label=name)
ax.set_xticks(xx); ax.set_xticklabels([SITE_NAME[s] for s in SITE_GEOM], rotation=15)
ax.set_ylabel("skor kemiripan rata-rata"); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=.3); ax.legend()
ax.set_title("Skor kemiripan per lokasi (batang galat = simpangan baku antar seed)")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/grafik_skor_lokasi.png", dpi=150); plt.show()

# %% [markdown]
# **Interpretasi (run 03/12/2026).**
#
# | Lokasi | A tanpa pretraining | B + MAE | D tanpa iklim |
# |---|---|---|---|
# | Gunung Honje | 0,48 ± 0,06 | **0,87 ± 0,03** | 0,63 ± 0,10 |
# | Alas Purwo | 0,03 ± 0,02 | **0,42 ± 0,17** | 0,61 ± 0,18 |
# | Cikepuh | 0,07 | 0,18 | 0,10 |
# | Meru Betiri | 0,00 | 0,07 | 0,36 |
# | Baluran | 0,00 | 0,03 | 0,08 |
# | Halimun-Salak | 0,00 | 0,02 | 0,01 |
#
# - **Model A** (tanpa pretraining) hampir hanya mengenali semenanjung itu sendiri; bahkan Honje yang bersebelahan dan
#   sudah dipakai badak hanya 0,48. Model ini **menghafal**.
# - **Model B** (dengan MAE) memberi skor bertingkat yang masuk akal: Honje tertinggi, lalu Alas Purwo, Cikepuh,
#   kemudian sisanya. Pretraining MAE membuat model lebih mampu **menggeneralisasi**.
# - **Batang galat Alas Purwo panjang (± 0,17)**: tiap seed memberi penilaian cukup berbeda. Angka 0,42 harus dibaca
#   sebagai "sedang, dengan ketidakpastian tinggi", bukan angka pasti.

# %% [markdown]
# ### 14.2 Faktor apa yang paling berbeda?
# Selisih rata-rata tiap kanal (dalam satuan simpangan baku Jawa) antara lokasi uji dan Semenanjung Ujung Kulon.
# Merah = lebih rendah dari Ujung Kulon, biru = lebih tinggi.

# %%
ref = X["pos"].astype(np.float32).mean((0, 2, 3)) * 4
diff = pd.DataFrame({SITE_NAME[s]: XS[s].astype(np.float32).mean((0, 2, 3)) * 4 - ref for s in TEST_SITES}, index=BANDS).T
diff.to_csv(f"{OUT_DIR}/tabel_selisih_faktor.csv")
fig, ax = plt.subplots(figsize=(14, 4))
im = ax.imshow(diff.values, cmap="RdBu", vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(N_CH)); ax.set_xticklabels(BANDS, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(diff))); ax.set_yticklabels(diff.index)
for i in range(diff.shape[0]):
    for j in range(N_CH):
        ax.text(j, i, f"{diff.values[i, j]:.1f}", ha="center", va="center", fontsize=6)
plt.colorbar(im, label="selisih (σ) terhadap Ujung Kulon"); ax.set_title("Perbedaan faktor lingkungan dibanding Semenanjung Ujung Kulon")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/heatmap_selisih_faktor.png", dpi=150); plt.show()
sync_to_drive(OUT_DIR)

# %% [markdown]
# **Interpretasi heatmap (run 03/12/2026).** Angka = selisih rata-rata dalam satuan simpangan baku (σ); |selisih| ≥ 1σ
# dianggap besar.
# - **Alas Purwo:** perbedaan besar **hanya pada iklim**: hujan tahunan −2,1σ, jumlah bulan kering +2,3σ, hujan bulan
#   terkering −2,2σ. Faktor lain (warna citra, NDVI, suhu, tutupan pohon, tutupan lahan) selisihnya di bawah 1σ;
#   jarak ke sungai +0,9σ (lebih jauh).
# - **Halimun-Salak:** lebih basah (+2,0σ), lebih tinggi (+2,2σ), dan lebih dingin (−1,8σ).
# - **Baluran:** paling kering (+3,3σ bulan kering) dan tutupan hutannya rendah (−1,5σ), dengan NDVI kemarau −1,3σ.
# - **Gunung Honje:** semua faktor ≤ 0,6σ, paling mirip semenanjung.
#
# Jadi pertanyaan utama untuk Alas Purwo bukan soal hutan, melainkan **apakah air dan kubangan cukup selama Juli–September**.

# %% [markdown]
# ---
# ## Bagian 15 — Peta Attention
# Ke bagian mana token [CLS] model B "melihat" saat memberi skor? Contoh patch Ujung Kulon (validasi) dan Alas Purwo.
#
# **Penjelasan.** Bobot attention token [CLS] di blok terakhir ditumpuk di atas citra warna asli. Area terang = bagian patch
# yang paling diperhatikan model. Ini membantu memeriksa apakah model melihat hal yang masuk akal (hutan, sungai, tepi pantai)
# dan bukan artefak (awan, batas data kosong).

# %%
mB = models[("B_mae", CFG["seeds"][0])]; mB.eval()
pick = [("Ujung Kulon (val)", X["pos"][p_va][:2]), ("Alas Purwo", XS["alas_purwo"][np.argsort(-score["alas_purwo"]["B"])[:1]]),
        ("Alas Purwo (skor rendah)", XS["alas_purwo"][np.argsort(score["alas_purwo"]["B"])[:1]])]
fig, ax = plt.subplots(2, 4, figsize=(13, 6.5)); c = 0
for title, xs in pick:
    for x in xs:
        xt = torch.from_numpy(x[None].astype(np.float32)).to(device)
        with torch.no_grad():
            p = torch.sigmoid(mB(xt)).item()
        att = mB.enc.cls_attention()[0].reshape(8, 8).cpu().numpy()
        v = x[[2, 1, 0]].astype(np.float32) * 4 * ch_std[[2, 1, 0], None, None] + ch_mean[[2, 1, 0], None, None]
        im_rgb = np.clip(v / 1500, 0, 1).transpose(1, 2, 0)
        ax[0, c].imshow(im_rgb); ax[0, c].set_title(f"{title}\nskor {p:.2f}", fontsize=9)
        ax[1, c].imshow(im_rgb); ax[1, c].imshow(np.kron(att, np.ones((4, 4))), alpha=.6, cmap="magma")
        ax[1, c].set_title("attention [CLS]", fontsize=9); c += 1
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/attention_map.png", dpi=140); plt.show()

# %% [markdown]
# **Interpretasi (run 03/12/2026).** Patch validasi Ujung Kulon mendapat skor ± 0,98 dengan perhatian tersebar di area hutan.
# Patch Alas Purwo terbaik juga ± 0,98 (hutan rapat), sedangkan patch Alas Purwo terendah ± 0,01. Jadi di dalam Alas Purwo
# ada bagian yang sangat mirip dan bagian yang tidak mirip sama sekali; kalau translokasi dikaji, lokasi pelepasan
# sebaiknya difokuskan pada blok-blok hijau di peta kemiripan (Bagian 14).

# %% [markdown]
# ---
# ## Bagian 16 — Simpan Ringkasan
# **Penjelasan.** Konfigurasi, metrik validasi, dan skor per lokasi disimpan ke `hasil_ringkas.json`, semua hasil diunggah
# ke Drive, lalu sesi GPU dimatikan (Colab otomatis; di Kaggle tekan *Stop session*) supaya kuota tidak terbuang.

# %%
summary = {"cfg": CFG, "validasi": tab_val.reset_index().to_dict("records"), "lokasi": tab_site.reset_index().to_dict("records")}
json.dump(summary, open(f"{OUT_DIR}/hasil_ringkas.json", "w"), indent=2, default=float)
sync_to_drive(OUT_DIR)
print(f"Selesai dalam {(time.time() - T_START) / 60:.1f} menit. Hasil di Drive → MyDrive/{DRIVE_FOLDER}/hasil:")
for f in sorted(os.listdir(OUT_DIR)): print(" -", f)
if runtime is not None and not IS_KAGGLE:              # Kaggle juga punya modul google.colab, tapi unassign() gagal di sana
    runtime.unassign()
elif IS_KAGGLE:
    print("Di Kaggle: hentikan sesi (Stop session) agar kuota GPU tidak terpakai.")

# %% [markdown]
# ---
# ## Bagian 17 — Kesimpulan: Bisakah Badak Jawa Dipindahkan ke Alas Purwo?
#
# ### 17.1 Apa yang ditunjukkan data proyek ini
# 1. **Hutannya mirip, iklimnya tidak.** Tutupan pohon (81% vs 90%), kehijauan vegetasi, suhu, dan topografi dataran rendah
#    Alas Purwo dekat dengan Semenanjung Ujung Kulon. Tanpa kanal iklim, model menilai 66% wilayah Alas Purwo mirip.
# 2. **Air adalah pembeda utama.** Alas Purwo menerima ± 1.900 mm hujan per tahun (Ujung Kulon ± 3.200 mm) dan punya
#    3 bulan kering (Juli–September, Agustus ± 32 mm), sedangkan Ujung Kulon tidak punya bulan kering sama sekali.
#    Sungai rata-rata juga lebih jauh (± 1,5 km vs ± 0,9 km). Dengan iklim diperhitungkan, hanya 35% wilayah Alas Purwo yang mirip.
# 3. **Alas Purwo bukan kandidat termirip.** Dari enam lokasi uji, Gunung Honje paling mirip (skor 0,87), lalu
#    Alas Purwo (0,42, dengan ketidakpastian ± 0,17). Lokasi lain di bawah 0,2.
#
# ### 17.2 Apa yang diketahui dari ilmu ekologi badak jawa
# - Badak jawa **minum dan berkubang setiap hari**; kubangan dipakai untuk mendinginkan tubuh dan membuang parasit.
#   Jadi tiga bulan kemarau adalah risiko nyata kalau sumber air dan kubangan di Alas Purwo mengering.
# - Di sisi lain, catatan sejarah menunjukkan badak jawa dulu tersebar di hampir seluruh Pulau Jawa, termasuk Jawa Timur,
#   pada ketinggian 2–2.135 m. Penelitian *historical baselines* (2026) menyimpulkan badak jawa sebenarnya **generalis
#   ekologi**; kesan bahwa ia hanya bisa hidup di hutan pantai yang basah muncul karena populasi terakhirnya kebetulan
#   bertahan di Ujung Kulon. Fosil badak di Jawa Timur mendukung bahwa wilayah ini pernah cocok.
# - Model kami hanya belajar dari habitat saat ini (dataran rendah yang sangat basah), sehingga cenderung
#   **meremehkan** lokasi yang berbeda iklim. Skor 0,42 adalah batas bawah kemiripan, bukan vonis tidak layak.
#
# ### 17.3 Risiko jika dipindahkan vs risiko jika tidak dipindahkan
# | | Risiko |
# |---|---|
# | **Dipindahkan** | stres dan penyakit saat translokasi (translokasi internal di Ujung Kulon pada November 2025 berakhir dengan kematian badak Musofa akibat infeksi parasit berat); kekurangan air saat kemarau; reproduksi sangat lambat (satu anak tiap 3–5 tahun), sehingga kehilangan beberapa individu berdampak besar; persaingan dengan banteng dan konflik dengan manusia |
# | **Tidak dipindahkan** | seluruh spesies (± 50–100 ekor) tetap berada di satu semenanjung yang terpapar tsunami dan aktivitas Anak Krakatau; daya dukung Ujung Kulon sudah dekat batas, jadi populasi sulit bertambah |
#
# ### 17.4 Jawaban
# **Memungkinkan, tetapi belum layak untuk segera dilakukan, dan Alas Purwo bukan pilihan pertama menurut data ini.**
#
# - Data proyek ini **tidak mendukung** kesimpulan bahwa badak pasti punah jika dipindah ke Alas Purwo: hutannya mirip,
#   luas daratannya lebih besar dari semenanjung, dan badak secara historis pernah hidup di Jawa Timur.
# - Data ini juga **tidak mendukung** bahwa badak pasti beradaptasi: perbedaan iklimnya besar (± 2σ pada tiga faktor
#   air), dan model hanya menilai 35% wilayahnya mirip. Tanpa pengelolaan air (kubangan buatan, sumber air permanen),
#   musim kemarau Juli–September adalah titik paling rawan.
# - Yang paling penting: risiko **punah sebagai spesies** tidak ditentukan oleh beberapa ekor yang dipindah, tetapi oleh
#   apakah seluruh populasi tetap berada di satu tempat. Karena itu para ahli sepakat populasi kedua tetap dibutuhkan;
#   pertanyaannya adalah **di mana dan bagaimana**, bukan perlu atau tidak.
# - Urutan yang masuk akal berdasarkan data ini: (1) memperkuat Gunung Honje/JRSCA yang paling mirip dan sudah dipakai
#   badak; (2) kajian lapangan Alas Purwo yang fokus pada air, kubangan, dan pakan di musim kemarau, terutama pada
#   blok-blok yang skornya tinggi di peta kemiripan; (3) pemeriksaan kesehatan ketat dan uji coba kecil sebelum
#   translokasi skala besar.
#
# *Batasan kesimpulan:* proyek ini memakai citra satelit dan data iklim, bukan survei lapangan. Ketersediaan pakan,
# kualitas air, penyakit, keamanan dari perburuan, dan penerimaan masyarakat tidak bisa diukur dari satelit dan harus
# menjadi bagian kajian resmi (BRIN dan Kementerian Kehutanan menyatakan kajian itu masih berlangsung).
#
# **Sumber pendukung:** Setiawan dkk. 2017 (*Conservation Letters*, risiko tsunami); Pachyderm No. 61 2019–2020
# (perilaku berkubang); Granger dkk. 2026 (*historical baselines*); Mongabay (Sept 2026, Anak Krakatau & kematian Musofa);
# NU Online (20/11/2026, wawancara A. H. Mustari, IPB); Katadata & Journal Arta (November 2026, status kajian Kemenhut/BRIN).
# Daftar pustaka lengkap (terbit 2021–2026) ada di Bagian 18.

# %% [markdown]
# ---
# ## Bagian 18 — Daftar Pustaka (2021–2026)
# **Penjelasan.** Bagian ini mencantumkan acuan ilmiah proyek, dibatasi pada terbitan lima tahun terakhir (2021–2026).
# Metode ViT dan MAE di sini **ditulis ulang dari nol berdasarkan gagasan di makalahnya**, bukan disalin dari kode tutorial
# atau repositori orang lain. Entri sudah dicek pada 06/12/2026 lewat halaman penerbit, arsip konferensi, atau katalog
# resmi datasetnya. Khusus no. 8, halamannya dicek lewat kutipan di artikel Mongabay dan Rhino Resource Center.
#
# ### 18.1 Metode (arsitektur dan pretraining)
# 1. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., dkk. (2021). *An image is worth
#    16x16 words: Transformers for image recognition at scale.* International Conference on Learning Representations (ICLR 2021).
#    arXiv:2010.11929. *(Pertama diunggah ke arXiv Oktober 2020; versi terbit di ICLR 2021.)*
# 2. He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022). *Masked autoencoders are scalable vision learners.*
#    Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 16000–16009. arXiv:2111.06377.
# 3. Cong, Y., Khanna, S., Meng, C., Liu, P., Rozi, E., He, Y., Burke, M., Lobell, D., & Ermon, S. (2022). *SatMAE: Pre-training
#    transformers for temporal and multi-spectral satellite imagery.* Advances in Neural Information Processing Systems 35
#    (NeurIPS 2022). arXiv:2207.08051.
#
# ### 18.2 Data
# 4. Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., dkk. (2021). *ERA5-Land: a
#    state-of-the-art global reanalysis dataset for land applications.* Earth System Science Data, 13(9), 4349–4383.
#    https://doi.org/10.5194/essd-13-4349-2021
# 5. Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., dkk. (2022). *ESA WorldCover
#    10 m 2021 v200* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.7254221
# 6. Pasquarella, V. J., Brown, C. F., Czerwinski, W., & Rucklidge, W. J. (2023). *Comprehensive quality assessment of optical
#    satellite imagery using weakly supervised video learning.* IEEE/CVF Conference on Computer Vision and Pattern Recognition
#    Workshops (CVPRW). https://doi.org/10.1109/CVPRW59228.2023.00206
#
# ### 18.3 Badak jawa dan habitatnya
# 7. Granger, M., Long, B., Hudson, M. A., Barnes, P. A., Hansford, J. P., Brook, S. M., Groenenberg, M., dkk. (2026).
#    *Historical baselines reveal suitable conservation landscapes for Javan and Sumatran rhinoceros.* Current Biology, 36(6),
#    1571–1579. https://doi.org/10.1016/j.cub.2026.02.001
# 8. Nardelli, F., & Robovský, J. (2022). New data on the ecology and conservation of the Javan rhinoceros *Rhinoceros
#    sondaicus* Desmarest, 1822 (Perissodactyla, Rhinocerotidae). *Gazella*, 49, 182–205.
# 9. Virtriana, R., Anggraini, T. S., Ihsan, K. T. N., Retnowati, D. A., Rohayani, P., & Harto, A. B. (2023). The land cover
#    change effect for Javan rhinoceros site suitability. *The International Archives of the Photogrammetry, Remote Sensing and
#    Spatial Information Sciences*, XLVIII-M-3-2023, 255–259. https://doi.org/10.5194/isprs-archives-XLVIII-M-3-2023-255-2023
#
# ### 18.4 Berita (konteks translokasi dan risiko)
# 10. Gokkon, B. (2025, 16 Desember). *Indonesia's 1st Javan rhino translocation ends in death, in conservation setback.*
#     Mongabay. https://news.mongabay.com/2025/12/indonesias-1st-javan-rhino-translocation-ends-in-death-in-conservation-setback/
# 11. Gokkon, B. (2026, 11 September). *Javan rhinos survive eruption in Indonesia, but single habitat leaves species vulnerable.*
#     Mongabay. https://news.mongabay.com/2026/09/javan-rhinos-survive-eruption-in-indonesia-but-single-habitat-leaves-species-vulnerable/
#
# ### 18.5 Di mana tiap acuan dipakai
# | No | Dipakai di | Untuk apa |
# |---|---|---|
# | 1 | Bagian 9 | Gagasan memotong input menjadi patch dan memprosesnya dengan self-attention (ViT) |
# | 2 | Bagian 9.3, 11 | Pretraining MAE: tutup 75% token, encoder hanya melihat token terlihat, decoder ringan, loss pada token tertutup |
# | 3 | Bagian 11 | Contoh penerapan MAE pada citra satelit multispektral. Proyek ini **tidak** mengimplementasikan SatMAE; yang dipakai MAE standar |
# | 4 | Bagian 4.2, 6 | Sumber data suhu udara |
# | 5 | Bagian 4.2, 6 | Sumber 7 kelas tutupan lahan |
# | 6 | Bagian 4.2 | Cloud Score+ untuk masker awan Sentinel-2 |
# | 7 | Bagian 17 | Badak jawa sebagai spesies generalis, rentang historis, dan kesesuaian lanskap |
# | 8 | Bagian 17 | Genetik, daya dukung, dan pakan di Ujung Kulon |
# | 9 | Bagian 17 | Pembanding studi kesesuaian habitat badak jawa berbasis penginderaan jauh dan tutupan lahan |
# | 10, 11 | Bagian 17 | Kematian badak Musofa pasca-translokasi, erupsi Anak Krakatau, dan risiko satu habitat |
#
# ### 18.6 Catatan
# - Sumber data yang makalah aslinya terbit sebelum 2021 (Sentinel-2, CHIRPS, NASADEM, Hansen GFC, JRC Global Surface Water,
#   HydroSHEDS) tidak dihitung di daftar ini. Nama sumber dan lisensinya ada di bagian *Lisensi data* pada `README.md`.
# - Sumber pendukung Bagian 17 yang terbit sebelum 2021 (Setiawan dkk. 2017; *Pachyderm* No. 61, 2019–2020) dan berita yang tautan
#   lengkapnya belum diperiksa ulang (NU Online, Katadata, Journal Arta) juga tidak dicantumkan di sini.
# - Jumlah halaman makalah no. 6 tidak dicantumkan karena katalog Earth Engine dan DOI-nya menulis rentang yang sedikit berbeda.
