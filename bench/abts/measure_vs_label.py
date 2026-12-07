#!/usr/bin/env python3
"""Do the dimensional measurements (weight, thickness, length) agree with the
expert labels? usage: measure_vs_label.py <dir with 04_Results/04_Res_Overview.xlsx>"""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

ov = pd.read_excel(f"{sys.argv[1]}/04_Results/04_Res_Overview.xlsx", sheet_name="Tabelle1")
ov.loc[ov["Sample nr."] == 64, "Length"] = 10.0
y = ov["Classification"].map({"Failure": 0, "Transition": 1, "Success": 2}).to_numpy()
T = ov[["Thickness1", "Thickness2", "Thickness3"]].replace(0, np.nan)
L = ov[["LengthA", "LengthB", "LengthC"]].replace(0, np.nan)
f = pd.DataFrame({
    "weight_mg": ov["Weight"],
    "thickness_mean": T.mean(axis=1), "thickness_cv": T.std(axis=1) / T.mean(axis=1),
    "thickness_missing": T.isna().sum(axis=1),
    "length_rel_mean": L.mean(axis=1) / ov["Length"],             # measured / nominal
    "length_rel_top": ov["LengthC"].replace(0, np.nan) / ov["Length"],
    "length_top_minus_bottom": (ov["LengthC"] - ov["LengthA"]) / ov["Length"],
})
rep = {"by_label_median": f.assign(label=ov["Classification"]).groupby("label").median().round(3).to_dict(),
       "spearman_vs_label": {}, "auc_failure_vs_rest": {}}
for c in f:
    ok = f[c].notna()
    rep["spearman_vs_label"][c] = round(spearmanr(f[c][ok], y[ok])[0], 3)
    a = roc_auc_score((y[ok] == 0), -f[c][ok])
    rep["auc_failure_vs_rest"][c] = round(max(a, 1 - a), 3)
X = f.fillna(-1)
P = ov[["Print Speed", "Fan Speed", "Layer Thickness", "Length"]]
for name, Z in {"measurements": X, "params+measurements": pd.concat([X, P], axis=1)}.items():
    acc = [accuracy_score(y, cross_val_predict(RandomForestClassifier(500, random_state=0, min_samples_leaf=2),
                                                 Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=s)))
           for s in range(5)]
    rep[f"rf_acc_{name}"] = [round(np.mean(acc), 3), round(np.std(acc), 3)]
print(json.dumps(rep, indent=1))
