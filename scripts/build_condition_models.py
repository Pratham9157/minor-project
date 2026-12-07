"""Build the two plate-data models used by the extra analysis layers (footcore/conditions.py).

1. Hallux valgus angle (HVA) estimate: ridge regression on the hallux contact-area share, trained ONLY inside the
   CAD WALK hallux valgus cohort (one device, one release, radiographic HVA as target). Because healthy and HV feet
   are never compared, the model cannot learn a dataset difference. Scored with leave-one-person-out CV per foot.
2. Healthy pixel reference (z-map): mean / SD of the unit-free canonical maps (each map divided by its own maximum)
   of the healthy CAD WALK trials. The cluster thresholds are calibrated on healthy people HELD OUT of the reference
   (person-wise 5-fold) with cluster-mass inference, so the reported false-flag rate is an out-of-sample number.

Usage: python scripts/build_condition_models.py <cadwalk_processed.npz> <radiographic_measurements.xlsx> <models_dir>
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from footcore.conditions import ZMAP_CHANNELS, find_clusters, max_mass, relative_maps  # noqa: E402
from hv_within_subject import read_hva  # noqa: E402

HVA_FEATURE = "hallux__area_pct"
SEVERE_HVA = 30.0          # moderate-to-severe deformity cut-off used for the screening flag


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))


def build_hva(z, hva_xlsx):
    names = list(z["feat_names"])
    F = pd.DataFrame({HVA_FEATURE: z["feats"][:, names.index(HVA_FEATURE)].astype(float)})
    F["subject"] = [str(s).split("_")[-1] for s in z["subject"]]
    F["side"] = [str(s)[0].upper() for s in z["side"]]
    F["label"] = z["label"]
    hva = read_hva(hva_xlsx)
    hv = F[(F.label == 1).to_numpy() & np.array([(s, d) in hva for s, d in zip(F.subject, F.side)])]
    D = hv.groupby(["subject", "side"])[HVA_FEATURE].median().reset_index()
    D["hva"] = [hva[(s, d)] for s, d in zip(D.subject, D.side)]
    X, y, g = D[[HVA_FEATURE]].to_numpy(), D.hva.to_numpy(), D.subject.to_numpy()
    pred, base = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        pred[te] = ridge().fit(X[tr], y[tr]).predict(X[te])
        base[te] = y[tr].mean()
    sev = (y >= SEVERE_HVA).astype(int)
    auc = roc_auc_score(sev, pred)
    # screening cut-off on the out-of-fold predictions (Youden index)
    cands = np.unique(np.round(pred, 1))
    J = [((pred >= c) & (sev == 1)).sum() / sev.sum() + ((pred < c) & (sev == 0)).sum() / (1 - sev).sum() - 1 for c in cands]
    cut = float(cands[int(np.argmax(J))])
    sens = float(((pred >= cut) & (sev == 1)).sum() / sev.sum())
    spec = float(((pred < cut) & (sev == 0)).sum() / (1 - sev).sum())
    final = ridge().fit(X, y)
    sc, rm = final.named_steps["standardscaler"], final.named_steps["ridgecv"]
    H = F[F.label == 0][[HVA_FEATURE]].dropna().to_numpy()
    ph = final.predict(H)
    out = {
        "format": "footcore-ridge-v1", "features": [HVA_FEATURE],
        "impute": [float(np.median(X))], "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
        "coef": np.ravel(rm.coef_).tolist(), "intercept": float(rm.intercept_), "alpha": float(rm.alpha_),
        "target": "radiographic hallux valgus angle (deg)",
        "train_range": {HVA_FEATURE: [float(X.min()), float(X.max())], "hva_deg": [float(y.min()), float(y.max())]},
        "severe_cutoff_deg": SEVERE_HVA, "screen_cutoff_pred_deg": cut,
        "cv": {"scheme": "leave-one-person-out, per foot (median of trials)", "n_feet": int(len(y)),
               "n_people": int(len(set(g))), "mae_deg": round(float(mean_absolute_error(y, pred)), 2),
               "baseline_mae_deg": round(float(mean_absolute_error(y, base)), 2),
               "spearman_rho": round(float(stats.spearmanr(pred, y)[0]), 3), "auroc_hva_ge_30": round(float(auc), 3),
               "screen_sensitivity": round(sens, 3), "screen_specificity": round(spec, 3)},
        "healthy_check": {"n_trials": int(len(ph)), "median_pred_deg": round(float(np.median(ph)), 1),
                          "share_flagged": round(float(np.mean(ph >= cut)), 3)},
    }
    print("HVA:", json.dumps(out["cv"]), "cut-off", cut, "healthy", out["healthy_check"])
    return out


def build_zmap(z):
    maps = z["maps"].astype(np.float32)
    label = np.asarray(z["label"])
    subj = np.array([str(s) for s in z["subject"]])
    rel = np.stack([relative_maps(m[0], m[1], m[2]) for m in maps])      # N, 3, L, W
    H = np.where(label == 0)[0]
    Z_THR, Q = 2.5, 95

    def reference(idx):
        return rel[idx].mean(0), rel[idx].std(0), (maps[idx, 2] > 0).mean(0)

    def masses(i, ref):
        cl = find_clusters(rel[i], maps[i, 2] > 0, *ref, z_thr=Z_THR)
        return max_mass(cl, "over"), max_mass(cl, "under")

    # null distribution: largest cluster mass in healthy people who are NOT in the reference (person-wise 5-fold)
    folds = list(GroupKFold(n_splits=5).split(H, groups=subj[H]))
    null = np.zeros((len(H), 2)); fold_of = np.zeros(len(H), int)
    for f, (tr, te) in enumerate(folds):
        ref = reference(H[tr])
        for k in te:
            null[k] = masses(H[k], ref); fold_of[k] = f
    thr = np.percentile(null, Q, axis=0)
    # honest false-flag rate: threshold chosen without the fold being scored
    nested = []
    for f in range(len(folds)):
        t = np.percentile(null[fold_of != f], Q, axis=0)
        nested.append(null[fold_of == f, 0] > t[0])
    healthy_rate = float(np.mean(np.concatenate(nested)))
    ref = reference(H)
    hv_rate = float(np.mean([masses(i, ref)[0] > thr[0] for i in np.where(label == 1)[0]]))
    print(f"cluster-forming z>={Z_THR}; mass thresholds over {thr[0]:.1f}, under {thr[1]:.1f}; "
          f"held-out healthy trials flagged {healthy_rate*100:.1f}%, hallux valgus trials flagged {hv_rate*100:.1f}%")
    r3 = lambda a: np.round(a, 4).tolist()
    mu, sd, pc = ref
    return {
        "format": "footcore-zmap-v2", "channels": list(ZMAP_CHANNELS),
        "source": f"CAD WALK healthy controls ({len(set(subj[H]))} people, {len(H)} stances)",
        "normalisation": "peak and pressure-time integral maps smoothed (sigma 0.8 cell) and divided by their own "
                         "maximum; contact = fraction of stance",
        "mean": r3(mu), "sd": r3(sd), "contact_prob": r3(pc),
        "z_threshold": Z_THR, "min_mass": [round(float(thr[0]), 2), round(float(thr[1]), 2)],
        "sd_floor": 0.05, "min_contact_prob": 0.5,
        "calibration": {"scheme": "cluster-mass inference; threshold = 95th percentile of the largest cluster mass in "
                                  "healthy people left out of the reference (person-wise 5-fold); rate checked on a "
                                  "fold not used to set the threshold",
                        "healthy_trials_flagged": round(healthy_rate, 3), "hv_trials_flagged": round(hv_rate, 3)},
    }


if __name__ == "__main__":
    npz, xlsx, outdir = sys.argv[1:4]
    z = np.load(npz, allow_pickle=True)
    hva_model = build_hva(z, xlsx)
    with open(os.path.join(outdir, "hva_severity_ridge.json"), "w", encoding="utf-8") as f:
        json.dump(hva_model, f, indent=1)
    zm = build_zmap(z)
    with open(os.path.join(outdir, "plantar_zmap.json"), "w", encoding="utf-8") as f:
        json.dump(zm, f, separators=(",", ":"))
    print("saved to", outdir)
