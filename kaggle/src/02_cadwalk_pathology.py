# KAGGLE: {"slug": "fa-02-cadwalk-pathology", "title": "FA-02 CAD WALK healthy vs hallux valgus (plate ML vs DL)", "gpu": true, "internet": true, "datasets": []}
# %% [markdown]
# # FA-02 · High-resolution plate: healthy vs hallux valgus, ML vs DL vs hybrid, + normative models
# Data: CAD WALK Healthy Controls (Zenodo 1265420) and Hallux Valgus pre-surgery (Zenodo 3406523), CC-BY-4.0,
# RSscan footscan plate (same modality as the project's 56×56 plate). Every trial is processed by `footcore`
# into the canonical foot frame (64×32) — the exact code path used for user uploads.
# Protocol: stratified 5-fold over subjects × repeats; subject score = mean over that subject's trials.

# %%
import os, glob, zipfile, subprocess, time, json, warnings
import numpy as np, pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")
subprocess.run("pip -q install nibabel", shell=True)
from footcore.bench import subject_folds, metrics, summarize, fmt, dump, ml_models
GPU = torch.cuda.is_available()
QUICK = not GPU
N_REPEATS = 1 if QUICK else 3
EPOCHS = 3 if QUICK else 40
OUT = WORK; RAW = os.path.join(TMP, "fa_raw"); os.makedirs(RAW, exist_ok=True)
print("GPU", GPU, "QUICK", QUICK)
ZEN = {"healthy": "https://zenodo.org/records/1265420/files/CAD_WALK_Healthy_Controls_Dataset.zip?download=1",
       "hv": "https://zenodo.org/records/3406523/files/CAD_WALK_Hallux_Valgus_PreSurgery.zip?download=1"}
for g, url in ZEN.items():
    d = f"{RAW}/{g}"
    if not glob.glob(f"{d}/**/*.nii*", recursive=True):
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        subprocess.run(["wget", "-q", "-O", f"{d}/z.zip", url], check=True)
        zipfile.ZipFile(f"{d}/z.zip").extractall(d); os.remove(f"{d}/z.zip")
        # nested zips?
        for z in glob.glob(f"{d}/**/*.zip", recursive=True):
            zipfile.ZipFile(z).extractall(os.path.dirname(z))
        print(g, "downloaded in", int(time.time() - t0), "s")
    print(g, len(glob.glob(f"{d}/**/*.nii*", recursive=True)), "nii;", "other files:",
          sorted({os.path.basename(p) for p in glob.glob(f"{d}/**/*", recursive=True) if not p.endswith(".nii")})[:15])

# %%
# metadata (demographics / HV angles) if present
for g in ZEN:
    for x in glob.glob(f"{RAW}/{g}/**/*.xls*", recursive=True)[:3]:
        if "walking_speed" in x: continue
        try:
            print(g, os.path.basename(x)); print(pd.read_excel(x).head(5).to_string()[:1500])
        except Exception as e:
            print(x, e)

# %%
# ===== Acquisition audit (E-004): are the two releases recorded the same way? =====
import nibabel as nib
from footcore.datasets.cadwalk import list_trials, process_trial
trials = list_trials(f"{RAW}/healthy", "healthy") + list_trials(f"{RAW}/hv", "hv")
aud = []
for t in trials[::7]:
    im = nib.load(t["path"]); a = np.asarray(im.dataobj)
    aud.append(dict(group=t["group"], zooms=tuple(round(float(z), 3) for z in im.header.get_zooms()), shape=a.shape[:2],
                    frames=a.shape[2] if a.ndim == 3 else 1, raw_max=float(a.max()), dtype=str(a.dtype)))
aud = pd.DataFrame(aud)
for g, d in aud.groupby("group"):
    print(f"--- {g}: zooms {d.zooms.value_counts().to_dict()}\n    grid {d['shape'].value_counts().head(4).to_dict()}"
          f"\n    frames median {d.frames.median()} [{d.frames.min()}-{d.frames.max()}], raw max median {d.raw_max.median():.1f}, dtype {d.dtype.unique()}")
for g in ZEN:
    for p in glob.glob(f"{RAW}/{g}/**/*.pdf", recursive=True) + glob.glob(f"{RAW}/{g}/**/*.txt", recursive=True)[:2]:
        try:
            if p.endswith(".pdf"):
                subprocess.run("pip -q install pypdf", shell=True); import pypdf
                txt = "\n".join(pg.extract_text() for pg in pypdf.PdfReader(p).pages)
            else:
                txt = open(p, errors="ignore").read()
            print(f"===== {g}: {os.path.basename(p)} =====\n{txt[:2500]}")
        except Exception as e:
            print(p, e)
# walking speed per group (covariate)
ws = []
for g in ZEN:
    for x in glob.glob(f"{RAW}/{g}/**/walking_speed*.xls*", recursive=True):
        try:
            # columns: Trial | - | Walking Speed (km/h) Left, Right | Stride Length | Stride Time; data from row 3
            d = pd.read_excel(x, header=None).iloc[3:, 2:4].apply(pd.to_numeric, errors="coerce")
            ws.append(dict(group=g, speed=float(np.nanmedian(d.to_numpy())) / 3.6))
        except Exception:
            pass
if ws:
    print("walking speed (m/s, per-subject median):", pd.DataFrame(ws).groupby("group").speed.describe().round(2).to_string())

# %%
if QUICK:
    import random; random.seed(0)
    subs = sorted({t["subject"] for t in trials}); keep = set([s for s in subs if s.startswith("healthy")][:12] + [s for s in subs if s.startswith("hv")][:12])
    trials = [t for t in trials if t["subject"] in keep]
print("trials", len(trials), "subjects", len({t["subject"] for t in trials}))

def work(t):
    try:
        step, flat = process_trial(t)
    except Exception as e:
        return None
    if step is None: return None
    return dict(t=t, peak=step.peak, pti=step.pti, contact=step.contact, video=step.video.astype(np.float16),
                flat=flat, side_geom=step.side_geometry, conf=step.medial_confidence)
t0 = time.time()
with ProcessPoolExecutor(os.cpu_count()) as ex:
    proc = [r for r in ex.map(work, trials, chunksize=16) if r is not None]
print(f"processed {len(proc)}/{len(trials)} in {time.time()-t0:.0f}s")
feat_names = sorted(set().union(*[p["flat"].keys() for p in proc]))
F = np.array([[p["flat"].get(k, np.nan) for k in feat_names] for p in proc], np.float32)
meta = pd.DataFrame([dict(subject=p["t"]["subject"], side=p["t"]["side"], trial=p["t"]["trial"],
                          label=int(p["t"]["group"] == "hv"), side_geom=p["side_geom"], conf=p["conf"]) for p in proc])
MAPS = np.stack([np.stack([p["peak"], p["pti"], p["contact"]]) for p in proc]).astype(np.float32)
VID = np.stack([p["video"] for p in proc])
np.savez_compressed(f"{OUT}/cadwalk_processed.npz", maps=MAPS.astype(np.float16), feats=F, feat_names=np.array(feat_names),
                    subject=meta.subject.values, side=meta.side.values, label=meta.label.values)
del proc
hi = meta.conf >= 0.5
print("side-from-geometry accuracy (confident):", (meta.side_geom[hi] == meta.side[hi]).mean(), "on", hi.mean())
print(meta.groupby("label").subject.nunique())

# %%
# Feature sanity: group medians of key clinical features
fdf = pd.DataFrame(F, columns=feat_names); fdf["label"] = meta.label.values
keys = ["stance_time_s", "contact_area_max_cm2", "foot_width_mm", "foot_length_mm", "peak_max_kpa", "hallux__peak_kpa", "mth1__peak_kpa", "mth23__peak_kpa", "mth45__peak_kpa",
        "hallux__impulse_pct", "mth1__impulse_pct", "medial_lateral_impulse_index", "arch_index", "cop_excursion_index",
        "forefoot_width_mm", "toes_impulse_pct"]
print(fdf.groupby("label")[keys].median().T.round(2))

# %%
# ===================== ML =====================
subj = meta.subject.values; y_tr = meta.label.values
sub_df = meta.groupby("subject").label.first()
S_ID = sub_df.index.values; S_Y = sub_df.values
def to_subject(p_trial, mask):
    return pd.Series(p_trial).groupby(subj[mask]).mean()

# absolute-unit features depend on device calibration; build a 'relative' set that transfers across devices
ABS_PREFIX = ("peak_max", "peak_p95", "peak_mean", "pti_", "force_max", "contact_area", "gradient_max", "foot_length",
              "foot_width", "forefoot_width", "heel_width", "stance_time", "cop_path", "cop_ap_velocity", "loading_rate")
ABS_SUFFIX = ("__peak_kpa", "__mean_peak_kpa", "__pti_kpas", "__gradient_kpa_mm")
rel_feats = [f for f in feat_names if not f.startswith(ABS_PREFIX) and not f.endswith(ABS_SUFFIX)]
# relative regional peak (peak / foot max) to keep distribution information without absolute units
for r in ["heel_medial", "heel_lateral", "midfoot_medial", "midfoot_lateral", "mth1", "mth23", "mth45", "hallux", "toes_lesser"]:
    fdf[f"{r}__peak_rel"] = fdf[f"{r}__peak_kpa"] / fdf["peak_max_kpa"]
    rel_feats.append(f"{r}__peak_rel")
FSETS = {"all": feat_names, "relative": rel_feats}
print("n feats all", len(feat_names), "relative", len(rel_feats))

results, oof_store = {}, {}
for fs_name, feats in FSETS.items():
    X = fdf[feats].to_numpy(float)
    for mn, mk in ml_models().items():
        reps = {}
        for r, k, trs, tes in subject_folds(S_ID, S_Y, 5, N_REPEATS):
            tr = np.isin(subj, list(trs)); te = np.isin(subj, list(tes))
            m = mk().fit(X[tr], y_tr[tr])
            ps = to_subject(m.predict_proba(X[te])[:, 1], te)
            reps.setdefault(r, pd.Series(np.nan, index=S_ID)).loc[ps.index] = ps.values
        results[f"ML/{mn}/{fs_name}"] = summarize([metrics(S_Y, v.values) for v in reps.values()])
        oof_store[f"ML/{mn}/{fs_name}"] = reps
print(fmt(results))

# %%
# ===================== DL =====================
from footcore import dl
def norm_maps(M):
    M = M.copy()
    for c in (0, 1):
        M[:, c] /= np.maximum(M[:, c].reshape(len(M), -1).max(1), 1e-6)[:, None, None]
    return M
def norm_vid(V):
    V = V.astype(np.float32)
    return (V / np.maximum(V.reshape(len(V), -1).max(1), 1e-6)[:, None, None, None])[:, None]
XM = norm_maps(MAPS)
XV = norm_vid(VID)

def dl_cv(make, X, epochs, bs, lr, aug, tag):
    reps = {}; t0 = time.time(); rng = np.random.RandomState(1)
    for r, k, trs, tes in subject_folds(S_ID, S_Y, 5, N_REPEATS):
        trs = sorted(trs); rng.shuffle(trs); nva = max(2, int(0.15 * len(trs)))
        va, trn = set(trs[:nva]), set(trs[nva:])
        mtr, mva, mte = np.isin(subj, list(trn)), np.isin(subj, list(va)), np.isin(subj, list(tes))
        dl.seed_all(100 * r + k)
        w = dl.subject_balanced_weights(subj[mtr], y_tr[mtr])
        model = dl.train_binary(make(), X[mtr], y_tr[mtr], w, X[mva], y_tr[mva], epochs=epochs, bs=bs, lr=lr, aug=aug, patience=8)
        ps = to_subject(dl.predict(model, X[mte]), mte)
        reps.setdefault(r, pd.Series(np.nan, index=S_ID)).loc[ps.index] = ps.values
    results[tag] = summarize([metrics(S_Y, v.values) for v in reps.values()]); oof_store[tag] = reps
    print(f"{tag} [{time.time()-t0:.0f}s]"); print(fmt({tag: results[tag]}))

dl_cv(lambda: dl.MapCNN(3), XM, EPOCHS, 64, 2e-3, dl.aug_map, "DL/map_cnn")
dl_cv(lambda: dl.VideoCNN(), XV, max(2, EPOCHS // 2), 32, 2e-3, dl.aug_map, "DL/video_cnn")

# %%
# ===================== Hybrid (late fusion) =====================
for a in ("ML/logreg/relative", "ML/xgb/relative", "ML/xgb/all"):
    for b in ("DL/map_cnn", "DL/video_cnn"):
        per = [metrics(S_Y, 0.5 * oof_store[a][r].values + 0.5 * oof_store[b][r].values) for r in oof_store[b]]
        results[f"HYB/{a.split('/',1)[1]}+{b.split('/')[1]}"] = summarize(per)
print(fmt({k: v for k, v in results.items() if k.startswith("HYB")}))

# %%
# ===================== Normative (unsupervised, healthy-only training) =====================
# (a) feature z-score model: mean |z| over relative features vs healthy training subjects
# (b) convolutional autoencoder on canonical maps: reconstruction error
Xr = fdf[rel_feats].to_numpy(float)
for tag in ("NORM/zscore", "NORM/autoencoder"):
    reps = {}
    for r, k, trs, tes in subject_folds(S_ID, S_Y, 5, N_REPEATS):
        tr = np.isin(subj, list(trs)) & (y_tr == 0); te = np.isin(subj, list(tes))
        if tag == "NORM/zscore":
            mu = np.nanmedian(Xr[tr], 0); sd = np.nanpercentile(Xr[tr], 84, 0) - np.nanpercentile(Xr[tr], 16, 0)
            z = np.abs((Xr[te] - mu) / np.maximum(sd / 2, 1e-6)); score = np.nanmean(np.clip(z, 0, 6), 1)
        else:
            dl.seed_all(r * 10 + k)
            ae = dl.MapAE(3).to(dl.DEV); opt = torch.optim.AdamW(ae.parameters(), 1e-3, weight_decay=1e-4)
            Xt = torch.as_tensor(XM[tr])
            for ep in range(EPOCHS):
                perm = torch.randperm(len(Xt))
                for i in range(0, len(perm), 64):
                    xb = Xt[perm[i:i+64]].to(dl.DEV); loss = ((ae(xb) - xb) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            ae.eval()
            with torch.no_grad():
                score = np.concatenate([((ae(torch.as_tensor(XM[te][i:i+256]).to(dl.DEV)) - torch.as_tensor(XM[te][i:i+256]).to(dl.DEV)) ** 2).mean((1, 2, 3)).cpu().numpy()
                                        for i in range(0, te.sum(), 256)])
        ps = to_subject(score, te)
        reps.setdefault(r, pd.Series(np.nan, index=S_ID)).loc[ps.index] = ps.values
    from sklearn.metrics import roc_auc_score
    results[tag] = {"auroc": {"mean": float(np.mean([roc_auc_score(S_Y, v.values) for v in reps.values()])),
                              "std": float(np.std([roc_auc_score(S_Y, v.values) for v in reps.values()]))},
                    "bal_acc": {"mean": float("nan"), "std": 0.0}, "f1": {"mean": float("nan"), "std": 0.0}}
    print(tag, "AUROC", round(results[tag]["auroc"]["mean"], 3))
dump(results, f"{OUT}/results_cadwalk.json")

# %%
# Leaderboard
lb = pd.DataFrame([dict(model=k, auroc=v["auroc"]["mean"], auroc_sd=v["auroc"]["std"], bal_acc=v["bal_acc"]["mean"],
                        f1=v["f1"]["mean"]) for k, v in results.items()]).sort_values("auroc", ascending=False)
lb.to_csv(f"{OUT}/leaderboard_cadwalk.csv", index=False); print(lb.to_string(index=False))

# %%
# ===================== Deployment artefacts =====================
import joblib
# 1) normative reference from ALL healthy trials (per-feature percentiles) -> used in reports
H = fdf[meta.label.values == 0]
norm = {f: [float(np.nanpercentile(H[f], q)) for q in (2.5, 16, 50, 84, 97.5)] for f in H.columns if f != "label"}
dump({"source": "CAD WALK healthy controls (55 subjects, 2640 stances)", "percentiles": [2.5, 16, 50, 84, 97.5],
      "features": norm}, f"{OUT}/normative_cadwalk.json")
# mean healthy canonical maps (relative) for visual comparison
np.savez_compressed(f"{OUT}/normative_maps.npz", mean=XM[meta.label.values == 0].mean(0), sd=XM[meta.label.values == 0].std(0))
# 2) final ML model on relative features (device-transferable)
for mn in ("logreg", "xgb"):
    m = ml_models()[mn]().fit(fdf[rel_feats].to_numpy(float), y_tr)
    joblib.dump({"model": m, "features": rel_feats, "task": "hallux_valgus_vs_healthy",
                 "cv": results[f"ML/{mn}/relative"]}, f"{OUT}/plate_hv_{mn}_relative.joblib")
    if mn == "logreg":   # version-proof deployment format (D-014)
        from footcore.linear_model import export_pipeline
        json.dump(export_pipeline(m, rel_feats, {"task": "hallux_valgus_vs_healthy", "cv": results["ML/logreg/relative"]}),
                  open(f"{OUT}/plate_hv_logreg_relative.json", "w"))
# 3) final MapCNN on all data (fixed epochs = EPOCHS)
dl.seed_all(0)
w = dl.subject_balanced_weights(subj, y_tr)
mc = dl.train_binary(dl.MapCNN(3), XM, y_tr, w, epochs=EPOCHS, bs=64, lr=2e-3, aug=dl.aug_map)
torch.save(mc.state_dict(), f"{OUT}/plate_hv_mapcnn.pt")
print(sorted(os.listdir(OUT)))
