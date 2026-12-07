#!/usr/bin/env python3
"""How much of the expert label do the four DoE parameters explain alone?
A baseline for the paper's 'enables early failure prediction' use case.
usage: param_baseline.py <dir with 04_Results/04_Res_Overview.xlsx (e.g. CTE export)>"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kruskal
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

ov = pd.read_excel(f"{sys.argv[1]}/04_Results/04_Res_Overview.xlsx", sheet_name="Tabelle1")
ov.loc[ov["Sample nr."] == 64, "Length"] = 10.0          # DoE/G-code value, see doc
y = ov["Classification"].map({"Failure": 0, "Transition": 1, "Success": 2}).to_numpy()
P = ["Print Speed", "Fan Speed", "Layer Thickness", "Length"]
X = ov[P].astype(float).copy()
X["layer_time_s"] = 2 * X["Length"] / X["Print Speed"]   # one pass along the wall and back (approx.)
rep = {"spearman_vs_ordinal_label": {}, "kruskal_p": {}}
for c in X.columns:
    r, p = spearmanr(X[c], y)
    rep["spearman_vs_ordinal_label"][c] = [round(r, 3), float(f"{p:.2g}")]
    rep["kruskal_p"][c] = float(f"{kruskal(*[X[c][y == k] for k in range(3)]).pvalue:.2g}")
# mean label score per level
rep["mean_score_by_level"] = {c: ov.assign(s=y).groupby(c)["s"].mean().round(2).to_dict() for c in P}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
rep["majority_baseline_acc"] = round(float(np.bincount(y).max() / len(y)), 3)
for name, m in {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                "random_forest": RandomForestClassifier(500, random_state=0, min_samples_leaf=2)}.items():
    accs, bals = [], []
    for seed in range(10):
        pr = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
        accs.append(accuracy_score(y, pr)); bals.append(balanced_accuracy_score(y, pr))
    rep[name] = dict(acc=round(np.mean(accs), 3), acc_sd=round(np.std(accs), 3),
                     balanced_acc=round(np.mean(bals), 3), confusion_seed0=confusion_matrix(
                         y, cross_val_predict(m, X, y, cv=cv)).tolist())
# failure vs not, the binary task
yb = (y == 0).astype(int)
from sklearn.metrics import roc_auc_score
pb = cross_val_predict(RandomForestClassifier(500, random_state=0, min_samples_leaf=2), X, yb, cv=cv, method="predict_proba")[:, 1]
rep["rf_failure_vs_rest_auc"] = round(roc_auc_score(yb, pb), 3)
# unanimous prints only: are parameters a cleaner predictor when experts agree?
v = ov[["Failure votes", "Transition votes", "Success votes"]].to_numpy()
u = (v == 3).any(1)
pr = cross_val_predict(RandomForestClassifier(500, random_state=0, min_samples_leaf=2), X[u], y[u], cv=cv)
rep["rf_unanimous_only"] = dict(n=int(u.sum()), acc=round(accuracy_score(y[u], pr), 3))
print(json.dumps(rep, indent=1))
