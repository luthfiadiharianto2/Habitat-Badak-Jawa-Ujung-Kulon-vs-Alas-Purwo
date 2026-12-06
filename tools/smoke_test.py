"""Uji cepat tanpa Earth Engine: jalankan Bagian 1–2 dan 7–16 dengan data sintetis.

Bagian 3–6 (login, Drive, Earth Engine) dilewati dan diganti stub. Tujuannya hanya menangkap bug
shape/loss/metrik sebelum notebook dijalankan sungguhan di Kaggle.
Pakai: python3 tools/smoke_test.py
"""
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "Proyek_Badak_ViT.py"


def code_cells(text):
    """Kembalikan daftar (judul_bagian, kode) untuk tiap sel kode."""
    out, section, kind, cur = [], "", None, []
    for line in text.splitlines() + ["# %%"]:
        m = re.match(r"^# %%( \[markdown\])?\s*$", line)
        if m:
            if kind == "code":
                out.append((section, "\n".join(cur)))
            elif kind == "markdown":
                h = [l for l in cur if l.startswith("# ## Bagian")]
                if h:
                    section = h[0]
            kind, cur = ("markdown" if m.group(1) else "code"), []
            continue
        cur.append(line)
    return out


def fake_group(n, cell0, rng, positive=False):
    """Patch int16 sintetis dengan pola kanal berbeda untuk positif vs negatif."""
    sys.path.insert(0, "")
    n_ch = 24
    base = rng.normal(0, 1, (n, n_ch, 32, 32)).astype(np.float32)
    if positive:
        base[:, 8:12] += 2.0          # "iklim" berbeda
        base[:, 14] += 1.0            # lebih berhutan
    x = np.clip(base * 300 + 1000, -30000, 30000).astype(np.int16)
    x[:, :, :2, :2] = -32768          # sedikit piksel kosong
    k = np.arange(n)
    if positive:                      # satu kawasan rapat (seperti semenanjung)
        cells = np.stack([cell0[0] + k % 20, cell0[1] - k // 20], 1)
    else:                             # tersebar di banyak ubin (seperti negatif/unlab)
        cells = np.stack([cell0[0] + (k * 13) % 300, cell0[1] - (k * 7) % 200], 1)
    cells = cells.astype(np.int32)
    return {"x": x, "land": np.ones((n, 32, 32), np.uint8), "inside": np.ones((n, 32, 32), np.uint8), "cell": cells}


def main():
    tmp = Path(tempfile.mkdtemp(prefix="badak_smoke_"))
    os.environ["BADAK_ROOT"] = str(tmp)
    os.environ["BADAK_QUICK"] = "1"
    (tmp / "data").mkdir(); (tmp / "hasil").mkdir()
    rng = np.random.default_rng(0)
    sites = ["honje", "alas_purwo", "halimun_salak", "cikepuh", "meru_betiri", "baluran"]
    groups = {"pos": fake_group(120, (12230, -793), rng, True), "neg": fake_group(400, (12300, -900), rng),
              "unlab": fake_group(300, (12500, -950), rng)}
    for k, s in enumerate(sites):
        groups[f"site_{s}"] = fake_group(60, (12600 + 30 * k, -800), rng, positive=(k % 2 == 0))
    for g, d in groups.items():
        np.savez_compressed(tmp / "data" / f"{g}_00.npz", **d)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: plt.close("all")

    ns = {"__name__": "__smoke__", "display": print}
    stub = """
SITE_NAME = {"ujung_kulon": "Semenanjung Ujung Kulon", "honje": "Gunung Honje", "alas_purwo": "Alas Purwo",
             "halimun_salak": "Halimun-Salak", "cikepuh": "Cikepuh", "meru_betiri": "Meru Betiri", "baluran": "Baluran"}
SITE_GEOM = {k: None for k in SITE_NAME}
TEST_SITES = [s for s in SITE_GEOM if s != "ujung_kulon"]
T_START = time.time()
rain_tab = pd.DataFrame({n: {**{"m%02d" % m: 100.0 + m for m in range(1, 13)}, "luas_darat_km2": 100.0}
                         for n in SITE_NAME.values()}).T
def upload(path): pass
def sync_to_drive(local_dir): pass
"""
    skip = ("## Bagian 3", "## Bagian 4", "## Bagian 5", "## Bagian 6")
    for i, (section, code) in enumerate(code_cells(SRC.read_text())):
        if code.lstrip().startswith("!pip") or any(s in section for s in skip):
            continue
        print(f"\n===== sel {i}: {section[4:40]} =====")
        exec(compile(code, f"<sel {i}>", "exec"), ns)
        if "## Bagian 2" in section:
            exec(stub, ns)
    print("\nUJI CEPAT LULUS. File hasil:", sorted(os.listdir(tmp / "hasil")))


if __name__ == "__main__":
    main()
