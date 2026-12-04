"""Loaders for insole datasets -> per-subject (left (T,8), right (T,8), fs, label, meta)."""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd


def _read_scut_xls(path: str) -> tuple[np.ndarray, float]:
    """SCUT insole .xls: columns time, L1..L8, R1..R8. time like '2020年12月04日 14:43:00:040'."""
    d = pd.read_excel(path)
    cols = [c for c in d.columns if re.fullmatch(r"[LR][1-8]", str(c).strip())]
    if len(cols) != 16:
        # header may not be on the first row
        raw = pd.read_excel(path, header=None)
        hdr = next(i for i in range(min(20, len(raw))) if "L1" in [str(x).strip() for x in raw.iloc[i]])
        d = pd.read_excel(path, header=hdr)
        cols = [c for c in d.columns if re.fullmatch(r"[LR][1-8]", str(c).strip())]
    X = d[sorted(cols, key=lambda c: (c[0] != "L", int(c[1])))].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    fs = 20.0
    try:
        t = d.iloc[:, 0].astype(str).str.extract(r"(\d+):(\d+):(\d+):(\d+)$").astype(float)
        secs = t[0] * 3600 + t[1] * 60 + t[2] + t[3] / 1000
        dt = np.diff(secs.to_numpy())
        dt = dt[(dt > 0) & (dt < 1)]
        if len(dt):
            fs = float(round(1.0 / np.median(dt)))
    except Exception:
        pass
    return np.nan_to_num(X), fs


def load_dfnds(root: str):
    """DFN-DS (MSSDA, AAAI 2025): 135 diabetic subjects, label 1 = DFN, 0 = DM without neuropathy."""
    info_path = next(p for p in glob.glob(os.path.join(root, "**", "*total_info*.xlsx"), recursive=True)
                     if not os.path.basename(p).startswith("~$"))
    info = pd.read_excel(info_path)
    info.columns = [str(c).strip() for c in info.columns]
    lab_col = next(c for c in info.columns if "DFN" in c)
    for _, r in info.iterrows():
        sid = int(r["Name"])
        cand = glob.glob(os.path.join(root, "**", f"{sid}.xls"), recursive=True)
        if not cand:
            continue
        X, fs = _read_scut_xls(cand[0])
        yield dict(dataset="dfnds", subject=f"dfnds_{sid}", left=X[:, :8], right=X[:, 8:], fs=fs,
                   label=int(str(r[lab_col]).strip().upper() == "DFN"),
                   meta=dict(age=r.get("Age"), sex=r.get("Sexual"), bmi=r.get("BMI"), duration=r.get("Duration")))


def load_plantpre(root: str):
    """PlantPre (SCUT): 48-49 elderly, fall-risk label from Berg balance scale (high-risk=1)."""
    meta = None
    csvs = glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
    if csvs:
        meta = pd.read_csv(csvs[0], encoding="utf-8-sig")
        meta = meta.set_index(meta.columns[0])
    for grp, lab in (("high-risk", 1), ("low-risk", 0)):
        for p in sorted(glob.glob(os.path.join(root, "**", grp, "*.xls"), recursive=True)):
            sid = int(os.path.basename(p).split(".")[0])
            X, fs = _read_scut_xls(p)
            m = {}
            if meta is not None and sid in meta.index:
                row = meta.loc[sid]
                m = {"age": row.get("Age"), "bmi": row.get("BMI"), "berg": row.get("total Berg score"),
                     "diabetes": row.filter(like="Diabetes").iloc[0] if len(row.filter(like="Diabetes")) else None}
            yield dict(dataset="plantpre", subject=f"plantpre_{sid}", left=X[:, :8], right=X[:, 8:], fs=fs,
                       label=lab, meta=m)


def load_gaitpdb(root: str):
    """PhysioNet gaitpdb: 8 force sensors under each foot, 100 Hz; PD (label 1) vs control (0).
    Files: <Study><Co|Pt><id>_<trial>.txt with columns time, L1..L8, R1..R8, totL, totR."""
    for p in sorted(glob.glob(os.path.join(root, "**", "*.txt"), recursive=True)):
        name = os.path.basename(p)
        m = re.match(r"^(Ga|Ju|Si)(Co|Pt)(\d+)_(\d+)\.txt$", name)
        if not m:
            continue
        X = np.loadtxt(p, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] < 17:
            continue
        yield dict(dataset="gaitpdb", subject=f"gaitpdb_{m.group(1)}{m.group(2)}{m.group(3)}",
                   left=X[:, 1:9], right=X[:, 9:17], fs=100.0, label=int(m.group(2) == "Pt"),
                   meta=dict(study=m.group(1), trial=int(m.group(4)), dual_task=int(m.group(4)) == 10))
