"""Ubah src/*.py (format '# %%') menjadi notebook .ipynb untuk Kaggle/Colab."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "src", ROOT / "notebooks"


def cells_from(text):
    cells, cur, kind = [], [], None
    for line in text.splitlines():
        m = re.match(r"^# %%( \[markdown\])?\s*$", line)
        if m:
            if kind is not None:
                cells.append((kind, cur))
            kind, cur = ("markdown" if m.group(1) else "code"), []
            continue
        cur.append(line)
    if kind is not None:
        cells.append((kind, cur))
    out = []
    for kind, lines in cells:
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        src = [l + "\n" for l in lines]
        if src:
            src[-1] = src[-1].rstrip("\n")
        cell = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        out.append(cell)
    return out


def build(py):
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "cells": cells_from(py.read_text())}
    dst = OUT / (py.stem + ".ipynb")
    dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print("→", dst.relative_to(ROOT), len(nb["cells"]), "sel")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for py in sorted(SRC.glob("*.py")):
        build(py)
