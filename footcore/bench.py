"""Benchmark utilities: subject-wise CV, metrics, dataset table builders (no torch)."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def subject_folds(subjects: np.ndarray, labels: np.ndarray, n_splits=5, n_repeats=3, seed=0):
    """Stratified folds over SUBJECTS. Yields (repeat, fold, train_subject_set, test_subject_set)."""
    from sklearn.model_selection import StratifiedKFold
    us = pd.DataFrame({"s": subjects, "y": labels}).groupby("s").y.first()
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for k, (tr, te) in enumerate(skf.split(us.index.values, us.values)):
            yield r, k, set(us.index.values[tr]), set(us.index.values[te])


def metrics(y, p, thr=0.5) -> dict:
    from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score,
                                 average_precision_score)
    y, p = np.asarray(y), np.asarray(p)
    out = {"n": int(len(y)), "pos": int(y.sum())}
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    out["bal_acc"] = float(balanced_accuracy_score(y, p >= thr))
    out["f1"] = float(f1_score(y, p >= thr, zero_division=0))
    out["brier"] = float(brier_score_loss(y, np.clip(p, 0, 1)))
    return out


def summarize(per_repeat: list[dict]) -> dict:
    keys = [k for k in per_repeat[0] if isinstance(per_repeat[0][k], float)]
    return {k: {"mean": float(np.mean([d[k] for d in per_repeat])), "std": float(np.std([d[k] for d in per_repeat]))}
            for k in keys}


def ml_models():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    return {
        "logreg": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                        LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)),
        "rf": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                    RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced",
                                                           random_state=0, n_jobs=-1)),
        "xgb": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                     XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.8,
                                                   colsample_bytree=0.5, verbosity=0)),
    }


def run_ml_cv(df: pd.DataFrame, feats: list[str], n_splits=5, n_repeats=3, seed=0, models=None) -> tuple[dict, dict]:
    """Subject-level table (one row per subject). Returns (summary per model, oof probs per model per repeat)."""
    models = models or ml_models()
    X = df[feats].to_numpy(float)
    y = df["label"].to_numpy(int)
    subj = df["subject"].to_numpy()
    res, oof = {}, {}
    for mn, mk in models.items():
        reps = {}
        for r, k, trs, tes in subject_folds(subj, y, n_splits, n_repeats, seed):
            tr = np.isin(subj, list(trs)); te = np.isin(subj, list(tes))
            m = mk().fit(X[tr], y[tr])
            reps.setdefault(r, np.full(len(y), np.nan))[te] = m.predict_proba(X[te])[:, 1]
        per = [metrics(y, p) for p in reps.values()]
        res[mn] = summarize(per)
        oof[mn] = reps
    return res, oof


def fmt(res: dict) -> str:
    lines = []
    for mn, r in res.items():
        lines.append(f"  {mn:24s} AUROC {r['auroc']['mean']:.3f}±{r['auroc']['std']:.3f}  "
                     f"BalAcc {r['bal_acc']['mean']:.3f}±{r['bal_acc']['std']:.3f}  F1 {r['f1']['mean']:.3f}")
    return "\n".join(lines)


def dump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, set):
            return sorted(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)


# ----------------------------------------------------------------------------- insole dataset builder

def build_insole_tables(records, layout_name: str):
    """records: iterable of dicts from footcore.datasets.insole_sets loaders (one per recording).
    Multiple recordings of the same subject (gaitpdb trials) are averaged at feature level.
    Returns (subject_df, stance_x (N,50,C), stance_subject, stance_label)."""
    from .insole_gait import LAYOUTS, N_NORM, _resample, remove_baseline, segment_stances, subject_features
    layout = LAYOUTS[layout_name]
    rows, xs, ss, ls = [], [], [], []
    for r in records:
        f = subject_features(r["left"], r["right"], r["fs"], layout)
        f.update(subject=r["subject"], label=r["label"])
        for k, v in r.get("meta", {}).items():
            f[f"meta_{k}"] = v
        rows.append(f)
        for side in ("left", "right"):
            S = remove_baseline(r[side])
            for a, b in segment_stances(r[side], r["fs"]):
                x = _resample(S[a:b], N_NORM).astype(np.float32)
                xs.append(np.concatenate([x, np.full((N_NORM, 1), (b - a) / r["fs"], np.float32)], 1))
                ss.append(r["subject"]); ls.append(r["label"])
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ("subject", "label") and not c.startswith("meta_")]
    agg = df.groupby("subject").agg({**{c: "mean" for c in num}, "label": "first"}).reset_index()
    return agg, np.stack(xs), np.array(ss), np.array(ls)


def insole_feature_sets(df: pd.DataFrame) -> dict:
    allf = [c for c in df.columns if c.startswith(("mean__", "asym__")) and "n_stances" not in c]
    bridge = [c for c in allf if c.startswith("mean__") and "var_" not in c]
    return {"all": allf, "bridge": bridge}
