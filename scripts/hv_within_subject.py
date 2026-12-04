"""E-007b: confound-free check of the plate HV model, inside the CAD WALK hallux valgus cohort.

E-004 and E-007 compare two separately collected releases (healthy vs HV), so any score can come from
acquisition or global gait differences rather than from the deformity. Subjects with UNILATERAL hallux
valgus give a clean contrast: affected vs unaffected foot, same person, same session, same device.

Tests:
  1. Does the deployed HV-vs-healthy model score the affected foot higher than the unaffected foot?
     (pairwise win rate per subject + sign test; AUROC over trials within unilateral subjects)
  2. Can a model trained ONLY within the HV cohort separate affected vs unaffected feet?
     (grouped CV by subject; logistic regression on relative features)
  3. Do features track the radiographic hallux valgus angle (HVA) per foot? (Spearman)

Usage: python scripts/hv_within_subject.py <processed.npz> <assessment_scores.xlsx> <radiographic.xlsx> <model.json>
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from footcore.linear_model import LinearModel  # noqa: E402


def read_hv_side(path: str) -> dict:
    df = pd.read_excel(path, header=None)
    out = {}
    for _, r in df.iterrows():
        s = str(r.iloc[0]).strip()
        if s.startswith("HV"):
            out[s] = str(r.iloc[2]).strip()
    return out


def read_hva(path: str) -> dict:
    df = pd.read_excel(path, header=None)
    out = {}
    for _, r in df.iterrows():
        s = str(r.iloc[0]).strip()
        if s.startswith("HV"):
            for side, col in (("L", 6), ("R", 7)):
                try:
                    v = float(r.iloc[col])
                    if np.isfinite(v):
                        out[(s, side)] = v
                except (TypeError, ValueError):
                    pass
    return out


def main(npz, scores_xlsx, radio_xlsx, model_json):
    z = np.load(npz, allow_pickle=True)
    names = list(z["feat_names"])
    F = pd.DataFrame(z["feats"].astype(float), columns=names)
    F["subject"] = [str(s).split("_")[-1] for s in z["subject"]]; F["side"] = [str(s)[0].upper() for s in z["side"]]; F["label"] = z["label"]
    hv = F[F.label == 1].copy()
    side_map = read_hv_side(scores_xlsx)
    hva = read_hva(radio_xlsx)
    print("HV foot column:", pd.Series(side_map).value_counts().to_dict())

    def affected(r):
        s = side_map.get(r.subject, "")
        if s.lower().startswith("both"):
            return 1
        if s.lower().startswith("left"):
            return int(r.side == "L")
        if s.lower().startswith("right"):
            return int(r.side == "R")
        return -1
    hv["affected"] = hv.apply(affected, axis=1)
    uni_subj = [s for s, v in side_map.items() if v.lower().startswith(("left", "right"))]
    uni = hv[hv.subject.isin(uni_subj) & (hv.affected >= 0)].copy()
    print(f"unilateral subjects {uni.subject.nunique()}  trials {len(uni)}  (affected {int(uni.affected.sum())})")

    out = {"n_unilateral_subjects": int(uni.subject.nunique()), "n_trials": int(len(uni))}

    # 1. deployed cross-cohort model
    m = LinearModel.load(model_json)
    X = uni[m.features].to_numpy(float) if all(f in uni for f in m.features) else None
    if X is None:
        missing = [f for f in m.features if f not in uni]
        for f in missing:  # derived *_peak_rel features are built in the kernel
            r = f[: -len("__peak_rel")]
            uni[f] = uni[f"{r}__peak_kpa"] / uni["peak_max_kpa"]
        X = uni[m.features].to_numpy(float)
    uni["p_cross"] = m.predict_proba(X)[:, 1]
    med = uni.groupby(["subject", "affected"]).p_cross.median().unstack()
    wins = int((med[1] > med[0]).sum()); n = int(med.notna().all(1).sum())
    out["cross_model"] = {
        "trial_auroc_affected_vs_unaffected": float(roc_auc_score(uni.affected, uni.p_cross)),
        "subject_pair_win_rate": wins / n, "sign_test_p": float(stats.binomtest(wins, n).pvalue),
        "median_score_affected": float(med[1].median()), "median_score_unaffected": float(med[0].median()),
    }
    print("1. cross-cohort model on unilateral subjects:", json.dumps(out["cross_model"], indent=1))

    # 2. within-cohort model (grouped CV, subject level)
    feats = m.features
    Xa = uni[feats].to_numpy(float); ya = uni.affected.to_numpy(int); g = uni.subject.to_numpy()
    aucs, pair_rates = [], []
    for rep in range(5):
        rng = np.random.default_rng(rep)
        perm_subj = {s: rng.random() for s in np.unique(g)}
        order = np.argsort([perm_subj[s] for s in g])
        oof = np.full(len(ya), np.nan)
        for tr, te in GroupKFold(5).split(Xa[order], ya[order], g[order]):
            tr, te = order[tr], order[te]
            pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
            pipe.fit(Xa[tr], ya[tr]); oof[te] = pipe.predict_proba(Xa[te])[:, 1]
        aucs.append(roc_auc_score(ya, oof))
        t = uni.assign(p=oof).groupby(["subject", "affected"]).p.median().unstack().dropna()
        pair_rates.append(float((t[1] > t[0]).mean()))
    out["within_model"] = {"trial_auroc_mean": float(np.mean(aucs)), "trial_auroc_sd": float(np.std(aucs)),
                           "subject_pair_win_rate_mean": float(np.mean(pair_rates))}
    print("2. within-HV model (grouped CV):", json.dumps(out["within_model"], indent=1))

    # paired per-feature differences (subject medians)
    rows = []
    for f in feats + ["peak_max_kpa", "hallux__peak_kpa", "mth1__peak_kpa", "contact_area_max_cm2"]:
        if f not in uni:
            continue
        t = uni.groupby(["subject", "affected"])[f].median().unstack().dropna()
        if len(t) < 6:
            continue
        d = t[1] - t[0]
        p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
        rows.append((f, float(d.median()), float((d > 0).mean()), float(p)))
    rows.sort(key=lambda r: r[3])
    k = len(rows)
    out["paired_features"] = [{"feature": f, "median_diff": md, "frac_pos": fp, "p": p, "p_bonf": min(1.0, p * k)}
                              for f, md, fp, p in rows[:12]]
    print("paired features (affected - unaffected), top 12 by p:")
    for r in out["paired_features"]:
        print(f"  {r['feature']:34s} diff {r['median_diff']:+.4g}  pos {r['frac_pos']:.2f}  p {r['p']:.3g}  bonf {r['p_bonf']:.3g}")

    # 3. HVA correlation, all HV feet with a measured angle
    hv["hva"] = [hva.get((s, sd), np.nan) for s, sd in zip(hv.subject, hv.side)]
    for f in feats:
        if f not in hv:
            r = f[: -len("__peak_rel")]
            hv[f] = hv[f"{r}__peak_kpa"] / hv["peak_max_kpa"]
    hv["p_cross"] = m.predict_proba(hv[feats].to_numpy(float))[:, 1]
    per_foot = hv.groupby(["subject", "side"]).median(numeric_only=True).dropna(subset=["hva"])
    corr = []
    for f in feats + ["p_cross"]:
        rho, p = stats.spearmanr(per_foot[f], per_foot["hva"], nan_policy="omit")
        corr.append((f, float(rho), float(p)))
    corr.sort(key=lambda r: r[2])
    out["n_feet_with_hva"] = int(len(per_foot))
    out["hva_spearman_top"] = [{"feature": f, "rho": r, "p": p, "p_bonf": min(1.0, p * len(corr))} for f, r, p in corr[:8]]
    out["hva_spearman_cross_model"] = next({"rho": r, "p": p} for f, r, p in corr if f == "p_cross")
    print(f"3. Spearman vs HVA on {len(per_foot)} feet (top 8):")
    for r in out["hva_spearman_top"]:
        print(f"  {r['feature']:34s} rho {r['rho']:+.3f}  p {r['p']:.3g}  bonf {r['p_bonf']:.3g}")
    print("  cross model score vs HVA:", out["hva_spearman_cross_model"])
    return out


if __name__ == "__main__":
    res = main(*sys.argv[1:5])
    if len(sys.argv) > 5:
        with open(sys.argv[5], "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
