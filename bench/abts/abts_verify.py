#!/usr/bin/env python3
"""Recompute the headline numbers of Abts et al., Sci. Data 2026
(doi:10.1038/s41597-026-08207-x) from the files of doi:10.48804/B0CMEN.

usage: abts_verify.py <stage dir> [h5_scan.csv] [png_names.txt]
  stage dir      : files staged by CAE (cae_dataverse_tool stage / clio-cae file::)
  h5_scan.csv    : output of h5_remote_scan.py (frame counts of the 256 HDF5 files)
  png_names.txt  : print PNG member names of 04_Res_Reduced_png.zip (CAE zip listing)
Prints a JSON report.
"""
import glob, json, os, re, sys
import numpy as np
import pandas as pd

stage = sys.argv[1]
rep = {}

# ---- 1. expert labels -------------------------------------------------------
ov = pd.read_excel(f"{stage}/04_Results/04_Res_Overview.xlsx", sheet_name="Tabelle1")
votes = ov[["Failure votes", "Transition votes", "Success votes"]].to_numpy(int)
n, k = votes.shape
rep["n_prints"] = int(n)
rep["raters_per_print"] = sorted(set(votes.sum(1).tolist()))
rep["class_counts"] = ov["Classification"].value_counts().to_dict()

# Fleiss' kappa
r = votes.sum(1)[0]
P_i = (np.sum(votes * (votes - 1), 1)) / (r * (r - 1))
p_j = votes.sum(0) / (n * r)
P_bar, P_e = P_i.mean(), np.sum(p_j ** 2)
rep["fleiss_kappa"] = round(float((P_bar - P_e) / (1 - P_e)), 4)

# majority vote and ties
cls = np.array(["Failure", "Transition", "Success"])
tie = (votes == 1).all(1)
rep["ties_1_1_1"] = int(tie.sum())
maj = np.where(tie, "Transition", cls[votes.argmax(1)])
rep["majority_matches_label"] = int((maj == ov["Classification"].to_numpy()).sum())
rep["tie_prints_labels"] = ov.loc[tie, "Classification"].value_counts().to_dict()

# unanimity per class: several definitions, the paper does not say which it used
unan = (votes == 3).any(1)
lab = ov["Classification"].to_numpy()
u = {}
for j, c in enumerate(cls):
    u[c] = {
        "unanimous/label_count": round(100 * float((unan & (lab == c)).sum() / (lab == c).sum()), 1),
        "unanimous_count": int((votes[:, j] == 3).sum()),
        "votes_share_in_unanimous": round(100 * float(3 * (votes[:, j] == 3).sum() / votes[:, j].sum()), 1),
        "agreement_P_j": round(100 * float(
            (votes[:, j] * (votes[:, j] - 1)).sum() / (votes[:, j] * (r - 1)).sum()), 1),
    }
rep["unanimity"] = u

# DoE: 8x8x4x4 levels, 256 unique combinations
doe = pd.read_csv(f"{stage}/01_Documentation/01_Doc_DOE/01_Doc_DoE.csv")
f = ["Print Speed (mm/s)", "Fan Speed (%)", "Layer Height (mm)", "Length (mm)"]
rep["doe_levels"] = {c: sorted(doe[c].unique().tolist()) for c in f}
rep["doe_unique_combinations"] = int(len(doe[f].drop_duplicates()))
m = doe.merge(ov, left_on="Sampel nr.", right_on="Sample nr.")
rep["doe_vs_overview_param_mismatch"] = int(
    ((m["Print Speed (mm/s)"] != m["Print Speed"]) | (m["Fan Speed (%)"] != m["Fan Speed"])
     | (m["Layer Height (mm)"] != m["Layer Thickness"]) | (m["Length (mm)"] != m["Length"])).sum())
rep["null_thickness_points"] = int((ov[["Thickness1", "Thickness2", "Thickness3"]] == 0).sum().sum())
rep["nan_thickness_points"] = int(ov[["Thickness1", "Thickness2", "Thickness3"]].isna().sum().sum())

# ---- 2. emissivity calibration ---------------------------------------------
rows = []
for p in sorted(glob.glob(f"{stage}/01_Documentation/01_Doc_Calibration/01_Doc_Cal_*_*.dat")):
    T, e = re.match(r".*_(\d+)_([\d.]+)\.dat$", p).groups()
    vals, hdr = [], {}
    for line in open(p, encoding="latin-1"):
        parts = line.strip().split(",")
        if re.match(r"\d\d:\d\d:\d\d", parts[0]):
            vals.append(float(parts[1]))
        elif len(parts) > 1 and parts[0].endswith(":"):
            hdr[parts[0][:-1]] = parts[1]
    rows.append(dict(T=int(T), eps=float(e), mean=np.mean(vals), n=len(vals),
                     dt=float(hdr.get("Resolution", "nan"))))
cal = pd.DataFrame(rows)
cal["err"] = cal["mean"] - cal["T"]
rep["cal_files"] = len(cal)
rep["cal_frames_per_file"] = [int(cal.n.min()), int(cal.n.max())]
rep["cal_sampling_dt_s"] = sorted(cal.dt.unique().tolist())
avg = cal.groupby("eps")["err"].mean()
a, b = np.polyfit(avg.index, avg.values, 1)
pred = a * avg.index + b
r2 = 1 - np.sum((avg.values - pred) ** 2) / np.sum((avg.values - avg.values.mean()) ** 2)
rep["cal_mean_error_by_eps"] = {str(k): round(float(v), 3) for k, v in avg.items()}
rep["cal_fit_from_dat"] = dict(slope=round(a, 3), intercept=round(b, 3), r2=round(float(r2), 4),
                               eps_zero=round(-b / a, 4))
rep["cal_paper_fit_root"] = round(84.848 / 104.21, 4)
# all points (not averaged) fit
a2, b2 = np.polyfit(cal.eps, cal.err, 1)
rep["cal_fit_all_points"] = dict(slope=round(a2, 3), intercept=round(b2, 3), eps_zero=round(-b2 / a2, 4))
# per-temperature zero crossing (is emissivity temperature independent?)
per_T = {}
for T, g in cal.groupby("T"):
    s, c = np.polyfit(g.eps, g.err, 1)
    per_T[int(T)] = round(-c / s, 3)
rep["cal_eps_zero_per_T"] = per_T

# ---- 3. raw HDF5 frame counts ----------------------------------------------
if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
    h = pd.read_csv(sys.argv[2])
    h = h[h.dataset == "temperature"]
    nfr = h["shape"].str.split("x").str[0].astype(int)
    rep["h5_files"] = int(len(h))
    rep["h5_shapes_tail"] = sorted(set(h["shape"].str.split("x", n=1).str[1]))
    rep["h5_dtypes"] = sorted(set(h["dtype"]))
    rep["h5_total_frames"] = int(nfr.sum())
    rep["h5_total_bytes"] = int(h["bytes"].sum())
    rep["h5_total_GB_GiB"] = [round(h["bytes"].sum() / 1e9, 1), round(h["bytes"].sum() / 2 ** 30, 1)]
    sec = nfr.sum() / 32
    rep["recording_time_at_32Hz"] = f"{int(sec // 3600)}h{int(sec % 3600 // 60):02d}m{int(sec % 60):02d}s"
    rep["h5_frames_min_max"] = [int(nfr.min()), int(nfr.max())]
    h = h.assign(nfr=nfr.values, print=h.file.str.extract(r"(\d+)\.h5")[0].astype(int).values)
    rep["h5_frames_print_226"] = int(h.loc[h["print"] == 226, "nfr"].iloc[0])
    if len(sys.argv) > 3:
        d = {}
        for l in open(sys.argv[3]):
            mm = re.match(r"04_Res_Red_(\d+)_f_(\d+)\.png", l.strip())
            d.setdefault(int(mm[1]), []).append(int(mm[2]))
        rep["png_print_images"] = sum(len(v) for v in d.values())
        exp = {p: -(-nf // 32) for p, nf in zip(h["print"], h["nfr"])}  # one PNG per 32 frames
        diff = {p: len(d.get(p, [])) - exp[p] for p in exp if len(d.get(p, [])) != exp[p]}
        rep["png_expected_ceil_n_over_32"] = int(sum(exp.values()))
        rep["png_vs_h5_mismatch_prints"] = diff

print(json.dumps(rep, indent=1, default=str))
