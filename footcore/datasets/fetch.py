"""Download public datasets from their original sources (used inside Kaggle notebooks; needs internet).

Each fetcher is idempotent and verifies what it extracted (the DFN-DS .rar is known to extract to
0-byte files with some 7z builds - see Information/meet1/session_summary.md).
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import zipfile

URLS = {
    "plantpre_git": "https://github.com/scut-bds/PlantPre.git",
    "mssda_git": "https://github.com/YuGuilliman/MSSDA.git",
    "gaitpdb_zip": "https://physionet.org/static/published-projects/gaitpdb/gait-in-parkinsons-disease-1.0.0.zip",
    "cadwalk_healthy": "https://zenodo.org/records/1265420/files/CAD_WALK_Healthy_Controls_Dataset.zip?download=1",
    "cadwalk_hv": "https://zenodo.org/records/3406523/files/CAD_WALK_Hallux_Valgus_PreSurgery.zip?download=1",
}


def _run(cmd: str) -> int:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        print(f"[fetch] '{cmd[:80]}' rc={r.returncode} {r.stderr[-300:]}")
    return r.returncode


def _nonempty(files) -> bool:
    return bool(files) and all(os.path.getsize(f) > 0 for f in files)


def fetch_plantpre(dest: str) -> str:
    d = os.path.join(dest, "PlantPre")
    if not glob.glob(f"{d}/**/high-risk/*.xls", recursive=True):
        _run(f"git clone --depth 1 {URLS['plantpre_git']} '{d}'")
    assert glob.glob(f"{d}/**/high-risk/*.xls", recursive=True), "PlantPre download failed"
    return d


def fetch_dfnds(dest: str) -> str:
    d = os.path.join(dest, "MSSDA")
    out = os.path.join(dest, "DFN-DS")
    if _nonempty(glob.glob(f"{out}/**/*.xls", recursive=True)):
        return out
    if not os.path.exists(d):
        _run(f"git clone --depth 1 {URLS['mssda_git']} '{d}'")
    rar = glob.glob(f"{d}/**/*.rar", recursive=True)
    assert rar, "DFN-DS.rar not found in MSSDA repo"
    os.makedirs(out, exist_ok=True)
    attempts = [
        f"unrar x -o+ '{rar[0]}' '{out}/'",
        f"(apt-get -qq install -y unrar >/dev/null 2>&1 || true) && unrar x -o+ '{rar[0]}' '{out}/'",
        f"pip -q install rarfile >/dev/null 2>&1; (apt-get -qq install -y unar >/dev/null 2>&1 || true) && unar -f -o '{out}' '{rar[0]}'",
        f"bsdtar -xf '{rar[0]}' -C '{out}'",
        f"7z x -y -o'{out}' '{rar[0]}'",
    ]
    for cmd in attempts:
        _run(cmd)
        xls = glob.glob(f"{out}/**/*.xls", recursive=True)
        if len(xls) >= 100 and _nonempty(xls):
            print(f"[fetch] DFN-DS extracted with: {cmd.split('&&')[-1].strip()[:40]}")
            return out
        shutil.rmtree(out, ignore_errors=True); os.makedirs(out, exist_ok=True)
    raise RuntimeError("Could not extract DFN-DS.rar with unrar/unar/bsdtar/7z (files empty or missing)")


def _zip(url: str, d: str, marker: str) -> str:
    if not glob.glob(f"{d}/**/{marker}", recursive=True):
        os.makedirs(d, exist_ok=True)
        z = os.path.join(d, "dl.zip")
        assert _run(f"wget -q -O '{z}' '{url}'") == 0, f"download failed: {url}"
        zipfile.ZipFile(z).extractall(d); os.remove(z)
        for inner in glob.glob(f"{d}/**/*.zip", recursive=True):
            zipfile.ZipFile(inner).extractall(os.path.dirname(inner))
    return d


def fetch_gaitpdb(dest: str) -> str:
    return _zip(URLS["gaitpdb_zip"], os.path.join(dest, "gaitpdb"), "*.txt")


def fetch_cadwalk(dest: str, which: str) -> str:
    return _zip(URLS[f"cadwalk_{which}"], os.path.join(dest, f"cadwalk_{which}"), "*.nii*")
