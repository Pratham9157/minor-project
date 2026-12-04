# KAGGLE: {"slug": "fa-01-insole-benchmarks", "title": "FA-01 Insole gait benchmarks (ML vs DL)", "gpu": true, "internet": true, "datasets": []}
# %% [markdown]
# # FA-01 · Insole gait benchmarks: ML vs DL vs hybrid (subject-wise CV)
# Datasets: **PlantPre** (fall risk, 49 elderly), **DFN-DS** (diabetic neuropathy DFN vs DM, 135),
# **PhysioNet gaitpdb** (Parkinson's vs control, 166; downloaded here).
# Protocol: stratified 5-fold over *subjects* × repeats; identical folds for every model.
# Models: (ML) logistic regression / random forest / XGBoost on subject gait features — full set and the
# plate-compatible *bridge* subset; (DL) 1-D ResNet on individual stances, averaged per subject;
# (Hybrid) late fusion of logreg + DL probabilities.

# %%
import os, glob, zipfile, time, json, subprocess, warnings
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
from footcore.bench import (build_insole_tables, insole_feature_sets, run_ml_cv, subject_folds, metrics,
                            summarize, fmt, dump)
from footcore.datasets.insole_sets import load_dfnds, load_plantpre, load_gaitpdb
GPU = torch.cuda.is_available()
QUICK = not GPU or os.environ.get("FA_QUICK") == "1"
N_REPEATS = 1 if QUICK else 3
EPOCHS = 4 if QUICK else 30
OUT = WORK
print("GPU", GPU, torch.cuda.get_device_name(0) if GPU else "", "QUICK", QUICK)

from footcore.datasets.fetch import fetch_plantpre, fetch_dfnds, fetch_gaitpdb
RAW = os.path.join(TMP, "fa_raw"); os.makedirs(RAW, exist_ok=True)

def root_of(marker, bases=(INPUT, RAW)):
    for base in bases:
        h = glob.glob(f"{base}/**/{marker}", recursive=True)
        if h: return os.path.dirname(h[0])

# Prefer an attached Kaggle dataset if present; otherwise fetch from the original public sources.
DFN_ROOT = root_of("final_135_5_total_info.xlsx")
if DFN_ROOT is None or not glob.glob(f"{DFN_ROOT}/**/*.xls", recursive=True):
    DFN_ROOT = fetch_dfnds(RAW)
PP_ROOT = os.path.dirname(root_of("high-risk/*.xls") or "")
if not PP_ROOT:
    PP_ROOT = fetch_plantpre(RAW)
GP = fetch_gaitpdb(RAW)
print("DFN", DFN_ROOT, len(glob.glob(f"{DFN_ROOT}/**/*.xls", recursive=True)), "files | PlantPre", PP_ROOT, "| gaitpdb", GP)
fmt_txt = glob.glob(f"{GP}/**/format.txt", recursive=True)
print(open(fmt_txt[0]).read()[:1500] if fmt_txt else "no format.txt")

# %%
def gaitpdb_records():
    for r in load_gaitpdb(GP):
        if r["meta"]["dual_task"]:
            continue          # usual walking only
        yield r

DATASETS = {
    "plantpre": (lambda: load_plantpre(PP_ROOT), "scut8"),
    "dfnds": (lambda: load_dfnds(DFN_ROOT), "scut8"),
    "gaitpdb": (gaitpdb_records, "gaitpdb8"),
}
tables = {}
for name, (fn, lay) in DATASETS.items():
    t0 = time.time()
    df, X, S, Y = build_insole_tables(fn(), lay)
    tables[name] = (df, X, S, Y, lay)
    df.to_csv(f"{OUT}/{name}_subjects.csv", index=False)
    print(f"{name}: subjects {len(df)} (pos {df.label.sum()}), stances {len(X)}  [{time.time()-t0:.0f}s]")

# %%
# sanity: channel timing per layout (which sensor peaks first/last) — verifies sensor identity assumptions
from footcore.insole_gait import LAYOUTS
for name, (df, X, S, Y, lay) in tables.items():
    tp = X[..., :-1].argmax(1).mean(0) / (X.shape[1] - 1)
    share = X[..., :-1].sum(1); share = (share / share.sum(1, keepdims=True)).mean(0)
    print(name, {n: (round(float(a), 2), round(float(b), 3)) for n, a, b in zip(LAYOUTS[lay]["names"], tp, share)})

# %%
from footcore import dl
results = {}
for name, (df, X, S, Y, lay) in tables.items():
    print(f"\n===== {name} =====")
    res = {}
    fsets = insole_feature_sets(df)
    oofs = {}
    for fs_name, feats in fsets.items():
        r, oof = run_ml_cv(df, feats, n_repeats=N_REPEATS)
        for mn, v in r.items():
            res[f"ML/{mn}/{fs_name}"] = v
        oofs[f"logreg/{fs_name}"] = oof["logreg"]
        oofs[f"xgb/{fs_name}"] = oof["xgb"]
    print(fmt(res))
    # ---- DL: stance CNN
    Xn = dl.normalize_stances(X)
    y_sub = df.set_index("subject").label
    subj_arr = df.subject.to_numpy(); y_arr = df.label.to_numpy()
    dl_reps = {}
    t0 = time.time()
    rng = np.random.RandomState(0)
    for r, k, trs, tes in subject_folds(subj_arr, y_arr, 5, N_REPEATS):
        trs = sorted(trs); rng.shuffle(trs)
        nva = max(2, int(0.15 * len(trs)))
        va_s, tr_s = set(trs[:nva]), set(trs[nva:])
        mtr, mva, mte = np.isin(S, list(tr_s)), np.isin(S, list(va_s)), np.isin(S, list(tes))
        dl.seed_all(r * 10 + k)
        model = dl.StanceCNN(Xn.shape[1])
        w = dl.subject_balanced_weights(S[mtr], Y[mtr])
        model = dl.train_binary(model, Xn[mtr], Y[mtr], w, Xn[mva], Y[mva], epochs=EPOCHS, bs=256, lr=2e-3,
                                aug=dl.aug_stance, patience=6)
        p = dl.predict(model, Xn[mte])
        ps = pd.Series(p).groupby(S[mte]).mean()
        dl_reps.setdefault(r, pd.Series(np.nan, index=subj_arr)).loc[ps.index] = ps.values
    per = [metrics(y_arr, v.values) for v in dl_reps.values()]
    res["DL/stance_cnn"] = summarize(per)
    print(f"  DL done in {time.time()-t0:.0f}s"); print(fmt({"DL/stance_cnn": res["DL/stance_cnn"]}))
    # ---- hybrid late fusion (same repeats/folds => same oof indexing)
    for base in ("logreg/all", "logreg/bridge", "xgb/all"):
        per = [metrics(y_arr, 0.5 * oofs[base][r] + 0.5 * dl_reps[r].values) for r in dl_reps]
        res[f"HYB/{base}+stance_cnn"] = summarize(per)
    print(fmt({k: v for k, v in res.items() if k.startswith("HYB")}))
    results[name] = res
    dump(res, f"{OUT}/results_{name}.json")
dump(results, f"{OUT}/results_insole.json")

# %%
# Final models for deployment (bridge features only: computable from plate data via the virtual insole)
import joblib
from footcore.bench import ml_models
for name, (df, X, S, Y, lay) in tables.items():
    feats = insole_feature_sets(df)["bridge"]
    m = ml_models()["logreg"]().fit(df[feats].to_numpy(float), df.label.to_numpy())
    joblib.dump({"model": m, "features": feats, "layout": lay, "dataset": name,
                 "cv": results[name].get("ML/logreg/bridge")}, f"{OUT}/insole_{name}_logreg_bridge.joblib")
    from footcore.linear_model import export_pipeline
    json.dump(export_pipeline(m, feats, {"layout": lay, "dataset": name, "cv": results[name].get("ML/logreg/bridge")}),
              open(f"{OUT}/insole_{name}_logreg_bridge.json", "w"))
print("saved models", glob.glob(f"{OUT}/*.joblib"))

# %%
# Leaderboard
rows = []
for ds, res in results.items():
    for mn, r in res.items():
        rows.append(dict(dataset=ds, model=mn, auroc=r["auroc"]["mean"], auroc_sd=r["auroc"]["std"],
                         bal_acc=r["bal_acc"]["mean"], f1=r["f1"]["mean"]))
lb = pd.DataFrame(rows).sort_values(["dataset", "auroc"], ascending=[True, False])
lb.to_csv(f"{OUT}/leaderboard_insole.csv", index=False)
print(lb.to_string(index=False))
