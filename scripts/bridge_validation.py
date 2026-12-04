"""E-006: does the virtual insole (plate -> sparse sensors) produce insole-like stances?

1. Virtual-insole features on CAD WALK healthy plate stances (2,640) vs real SCUT insole stances
   (PlantPre low-risk = closest 'healthy' insole cohort) -> standardized mean difference per feature.
2. If models are installed: predicted probabilities of each insole-cohort model on healthy plate feet
   (healthy adults should mostly score low for Parkinson's / DFN).
Usage: python scripts/bridge_validation.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from footcore.insole_gait import LAYOUTS, remove_baseline, segment_stances, stance_features, virtual_insole  # noqa: E402


_CACHE = {}


def plate_rows(layout_name, n=600):
    if not _CACHE:
        d = np.load(os.path.join(ROOT, "data_local", "cadwalk_healthy.npz"))
        _CACHE.update(video=d["video"], feat_names=list(d["feat_names"]), feats=d["feats"])
    d = _CACHE
    fn = d["feat_names"]; F = d["feats"]
    idx = np.random.RandomState(0).choice(len(F), min(n, len(F)), replace=False)
    rows = []
    for i in idx:
        L, W = F[i, fn.index("foot_length_mm")], F[i, fn.index("foot_width_mm")]
        S = virtual_insole(d["video"][i].astype(np.float32), L, W, LAYOUTS[layout_name])
        rows.append(stance_features(S, float(F[i, fn.index("stance_time_s")]), LAYOUTS[layout_name]))
    return pd.DataFrame(rows)


def insole_rows(npz, layout_name, label=0, n=3000):
    z = np.load(npz); d = {"x": z["x"], "label": z["label"]}
    sel = np.where(d["label"] == label)[0]
    sel = np.random.RandomState(0).choice(sel, min(n, len(sel)), replace=False)
    # stance tensors were saved (N, 50, C [+duration])
    rows = []
    for i in sel:
        x = d["x"][i]
        S, dur = (x[:, :-1], float(x[0, -1])) if x.shape[1] == len(LAYOUTS[layout_name]["names"]) + 1 else (x, 0.7)
        rows.append(stance_features(S, dur, LAYOUTS[layout_name]))
    return pd.DataFrame(rows)


def smd(a, b):
    out = {}
    for c in a.columns.intersection(b.columns):
        x, y = a[c].dropna(), b[c].dropna()
        if len(x) > 5 and len(y) > 5:
            out[c] = (x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2 + 1e-12)
    return pd.Series(out)


def main():
    res = {}
    npz = os.path.join(ROOT, "data_local", "plantpre_stances.npz")
    if os.path.exists(npz):
        P = plate_rows("scut8"); Q = insole_rows(npz, "scut8", label=0)
        s = smd(P, Q).sort_values(key=np.abs, ascending=False)
        res["scut8_plate_vs_plantpre_lowrisk"] = {"median_abs_smd": float(s.abs().median()),
                                                  "frac_abs_smd_lt_0.5": float((s.abs() < 0.5).mean()),
                                                  "worst": s.head(8).round(2).to_dict()}
        print(json.dumps(res, indent=1))
    man_p = os.path.join(ROOT, "models", "manifest.json")
    if os.path.exists(man_p):
        from footcore.linear_model import LinearModel
        man = json.load(open(man_p))
        for m in man["models"]:
            if m["input"] != "virtual_insole_bridge":
                continue
            lm = LinearModel.load(os.path.join(ROOT, "models", m["file"]))
            P = plate_rows(lm.d["layout"], n=400)
            X = np.array([[r.get(k.replace("mean__", ""), np.nan) for k in lm.features] for _, r in P.iterrows()], float)
            p = lm.predict_proba(X)[:, 1]
            res[f"healthy_plate_scores_{m['task']}"] = {"median": float(np.median(p)), "frac_ge_0.5": float((p >= 0.5).mean())}
        print(json.dumps(res, indent=1))
    os.makedirs(os.path.join(ROOT, "experiments", "results", "local"), exist_ok=True)
    with open(os.path.join(ROOT, "experiments", "results", "local", "bridge_validation.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
