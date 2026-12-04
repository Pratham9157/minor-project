"""Build per-subject insole gait feature table + per-stance tensors. Usage: build_insole_features.py <dataset> <root> <out_prefix>"""
import sys, os, warnings, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
from footcore.datasets.insole_sets import load_dfnds, load_plantpre, load_gaitpdb
from footcore.insole_gait import subject_features, segment_stances, _resample, N_NORM, LAYOUTS, remove_baseline

def main(ds, root, out):
    loader = dict(dfnds=load_dfnds, plantpre=load_plantpre, gaitpdb=load_gaitpdb)[ds]
    layout = LAYOUTS['gaitpdb8' if ds == 'gaitpdb' else 'scut8']
    rows, tens, tsub, tlab, tside = [], [], [], [], []
    for r in loader(root):
        f = subject_features(r['left'], r['right'], r['fs'], layout)
        f.update(subject=r['subject'], label=r['label'], dataset=ds, fs=r['fs'], **{f'meta_{k}': v for k, v in r['meta'].items()})
        rows.append(f)
        for side in ('left', 'right'):
            S = remove_baseline(r[side])
            for a, b in segment_stances(S, r['fs']):
                tens.append(_resample(S[a:b], N_NORM).astype(np.float32)); tsub.append(r['subject']); tlab.append(r['label']); tside.append(side[0].upper())
        print(r['subject'], r['label'], 'stances L/R', f.get('mean__n_stances'), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out + '_subjects.csv', index=False)
    np.savez_compressed(out + '_stances.npz', x=np.stack(tens), subject=np.array(tsub), label=np.array(tlab), side=np.array(tside))
    print(df.shape, 'labels', df.label.value_counts().to_dict(), 'stances', len(tens))

if __name__ == '__main__':
    main(*sys.argv[1:4])
