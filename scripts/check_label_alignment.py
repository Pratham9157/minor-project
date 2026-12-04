"""Sanity check: does subject metadata (weight/BMI) correlate with raw pressure magnitude? (positive control for file<->label alignment)"""
import sys, os, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from scipy.stats import spearmanr
from footcore.datasets.insole_sets import _read_scut_xls
from footcore.insole_gait import remove_baseline, segment_stances
def mag(X):
    vals=[]
    for S in (X[:, :8], X[:, 8:]):
        S0 = remove_baseline(S); segs = segment_stances(S, 20.0)
        if segs: vals.append(np.median([S0[a:b].sum(1).max() for a, b in segs]))
    return np.mean(vals) if vals else np.nan
root = '../dataset testing/'
# PlantPre positive control: weight
meta = pd.read_csv(root + 'PlantPre/label & health information.csv', encoding='utf-8-sig').set_index('Num')
m, w = [], []
for p in glob.glob(root + 'PlantPre/*-risk/*.xls'):
    sid = int(os.path.basename(p)[:-4])
    if sid in meta.index:
        X, _ = _read_scut_xls(p); m.append(mag(X)); w.append(meta.loc[sid, 'Weight(kg)'])
print('PlantPre  weight vs peak-load  spearman r=%.2f p=%.3g n=%d' % (*spearmanr(m, w, nan_policy='omit'), len(m)))
info = pd.read_excel(root + 'dfn_ds/DFN-DS/final_135_5_total_info.xlsx')
m, b, lab, age = [], [], [], []
for _, r in info.iterrows():
    X, _ = _read_scut_xls(root + f"dfn_ds/DFN-DS/total_plantar_dataset/{int(r['Name'])}.xls"); m.append(mag(X)); b.append(r['BMI']); age.append(r['Age']); lab.append(r['DFN / DM'])
print('DFN-DS    BMI vs peak-load     spearman r=%.2f p=%.3g n=%d' % (*spearmanr(m, b, nan_policy='omit'), len(m)))
m = np.array(m); lab = np.array(lab)
print('DFN-DS peak-load median DFN %.1f vs DM %.1f' % (np.nanmedian(m[lab == 'DFN']), np.nanmedian(m[lab == 'DM'])))
