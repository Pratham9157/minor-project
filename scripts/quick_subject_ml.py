import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from xgboost import XGBClassifier
for name in sys.argv[1:]:
    df = pd.read_csv(f'data_local/{name}_subjects.csv')
    y = df.label.values
    allf = [c for c in df.columns if c.startswith(('mean__','asym__')) and 'n_stances' not in c]
    bridge = [c for c in allf if c.startswith('mean__') and 'var_' not in c]
    sets = {'all': allf, 'bridge(plate-compatible)': bridge}
    models = {'logreg': lambda: make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000)),
              'rf': lambda: make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(500, min_samples_leaf=3, class_weight='balanced', random_state=0)),
              'xgb': lambda: make_pipeline(SimpleImputer(strategy='median'), XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, verbosity=0))}
    print(f'== {name}: n={len(y)} pos={y.sum()}  n_feats all={len(allf)} bridge={len(bridge)}')
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    for sn, cols in sets.items():
        X = df[cols].values.astype(float)
        for mn, mk in models.items():
            aucs, bas = [], []
            for tr, te in cv.split(X, y):
                m = mk().fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
                aucs.append(roc_auc_score(y[te], p)); bas.append(balanced_accuracy_score(y[te], p > 0.5))
            print(f'   {sn:26s} {mn:7s} AUROC {np.mean(aucs):.3f}±{np.std(aucs):.3f}  BalAcc {np.mean(bas):.3f}')
