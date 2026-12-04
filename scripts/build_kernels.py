"""Build Kaggle notebooks from kaggle/src/*.py (percent format) into kaggle/kernels/<slug>/.

Header line in each source:  # KAGGLE: {"slug": "...", "title": "...", "gpu": true, "internet": true,
                                         "datasets": [...], "kernels": [...]}
The current footcore package is embedded (base64 zip) in the first code cell, so every run records the
exact code version it used and no separate code dataset has to be versioned.
Usage: python scripts/build_kernels.py [name-substring ...]
"""
import base64
import io
import json
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "src")
OUT = os.path.join(ROOT, "kaggle", "kernels")
NB_DIR = os.path.join(ROOT, "notebooks")
USER = os.environ.get("KAGGLE_USERNAME", "your-kaggle-username")  # set KAGGLE_USERNAME before building


def footcore_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, _, fns in os.walk(os.path.join(ROOT, "footcore")):
            if "__pycache__" in dp:
                continue
            for fn in fns:
                if fn.endswith(".py"):
                    full = os.path.join(dp, fn)
                    z.write(full, os.path.relpath(full, ROOT))
    return base64.b64encode(buf.getvalue()).decode()


BOOT = '''# Bootstrap: unpack the embedded footcore package (built by scripts/build_kernels.py)
# Runs on Kaggle and locally. Locally: FA_WORK = output folder, FA_INPUT = folder with earlier run outputs.
import base64, io, zipfile, sys, os, tempfile
ON_KAGGLE = os.path.isdir("/kaggle/working")
WORK = "/kaggle/working" if ON_KAGGLE else os.path.abspath(os.environ.get("FA_WORK", "fa_outputs"))
INPUT = "/kaggle/input" if ON_KAGGLE else os.path.abspath(os.environ.get("FA_INPUT", "."))
TMP = "/tmp" if ON_KAGGLE else tempfile.gettempdir()
os.makedirs(WORK, exist_ok=True)
_FC = "{b64}"
zipfile.ZipFile(io.BytesIO(base64.b64decode(_FC))).extractall(os.path.join(WORK, "src"))
sys.path.insert(0, os.path.join(WORK, "src"))
import footcore; print("footcore", footcore.__version__, "| kaggle" if ON_KAGGLE else "| local", "| outputs ->", WORK)
'''


def cells_from_percent(text: str):
    cells, cur, kind = [], [], "code"
    for line in text.splitlines():
        m = re.match(r"^# %%(.*)$", line)
        if m:
            if any(l.strip() for l in cur):
                cells.append((kind, cur))
            kind = "markdown" if "[markdown]" in m.group(1) else "code"
            cur = []
            continue
        if line.startswith("# KAGGLE:"):
            continue
        cur.append(line[2:] if kind == "markdown" and line.startswith("# ") else ("" if kind == "markdown" and line == "#" else line))
    if any(l.strip() for l in cur):
        cells.append((kind, cur))
    return cells


def build(path: str):
    text = open(path, encoding="utf-8").read()
    if "__SAMPLE_B64__" in text:   # embed the project's sample recording (compressed npz, ~90 KB)
        import numpy as np
        a = np.load(os.path.join(ROOT, "data_local", "sir_sample_left.npy")).astype(np.float32)
        b = io.BytesIO(); np.savez_compressed(b, frames=a)
        text = text.replace("__SAMPLE_B64__", base64.b64encode(b.getvalue()).decode())
    hdr = re.search(r"^# KAGGLE:\s*(\{.*\})\s*$", text, re.M)
    if not hdr:
        raise SystemExit(f"{path}: missing '# KAGGLE: {{...}}' header")
    meta = json.loads(hdr.group(1))
    if CPU_ONLY:
        meta["gpu"] = False
    slug = meta["slug"]
    cells = cells_from_percent(text)
    nb_cells = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": BOOT.format(b64=footcore_b64()).splitlines(True)}]
    for kind, lines in cells:
        src = "\n".join(lines).strip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb_cells.append(c)
    nb = {"cells": nb_cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    d = os.path.join(OUT, slug)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{slug}.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    # local copy to open in Jupyter / VS Code (same notebook, runs locally too)
    os.makedirs(NB_DIR, exist_ok=True)
    with open(os.path.join(NB_DIR, f"{slug}.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    km = {
        "id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": bool(meta.get("gpu", False)), "enable_tpu": False,
        "enable_internet": bool(meta.get("internet", True)),
        "dataset_sources": meta.get("datasets", []), "competition_sources": [],
        "kernel_sources": [k.replace("{USER}", USER) for k in meta.get("kernels", [])], "model_sources": [],
    }
    if meta.get("gpu"):
        km["machine_shape"] = meta.get("machine", "NvidiaTeslaT4")
    with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(km, f, indent=1)
    print("built", d, "gpu" if meta.get("gpu") else "cpu")
    return d


CPU_ONLY = "--cpu" in sys.argv

if __name__ == "__main__":
    filt = [a for a in sys.argv[1:] if not a.startswith("--")]
    for fn in sorted(os.listdir(SRC)):
        if fn.endswith(".py") and (not filt or any(s in fn for s in filt)):
            build(os.path.join(SRC, fn))
