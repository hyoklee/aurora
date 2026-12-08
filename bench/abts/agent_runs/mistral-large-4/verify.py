#!/usr/bin/env python
"""verify.py - verify the claims of Abts et al. 2026, "An infrared thermal image
dataset for failure detection in fused filament fabrication" (Scientific Data,
doi:10.1038/s41597-026-08207-x; text in paper.txt) against the part of the
KU Leuven RDR dataset (doi:10.48804/B0CMEN) ingested into the running clio-core
runtime by abts_omni.yaml.

Run from this directory:
    source ./clio_env.sh
    /lus/flare/projects/IOWarp/hyoklee/abts/venv/bin/python verify.py

ALL data is read from clio-core via cte_read (cr.*); nothing is downloaded and
no clio runtime is started/stopped. Prints a report and writes results.json
next to this script.
"""
import io
import json
import os
import re
import struct
import sys
import time
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cte_read as cr

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
TIMES = {}
R = {}  # results


def tick(name, t0):
    TIMES[name] = round(time.time() - t0, 2)
    print(f"  [timing] {name}: {TIMES[name]:.2f} s", flush=True)


def section(title):
    print(f"\n=== {title} ===", flush=True)


# ---------------------------------------------------------------- connect
t = time.time()
rows = cr.manifest()
R["manifest_rows"] = len(rows)
tick("connect + cr.manifest()", t)


def get_bytes(path):
    r = next(x for x in rows if x["path"] == path)
    return cr.read_bytes(r["tag"])


def tag_of(path):
    return next(x for x in rows if x["path"] == path)["tag"]


# ---------------------------------------------------------------- 1. README
section("1. 00_README.txt")
t = time.time()
readme = get_bytes("00_README.txt").decode("utf-8", "replace")
tick("read 00_README.txt", t)
R["readme_png_counts"] = re.findall(r"\((\d[\d.,]*)\s*images?", readme) + re.findall(
    r"Image \((\d+) in total\)", readme)
R["readme_license"] = re.search(r"License:\s*(\S+)", readme).group(1)
R["readme_cal_temp_range"] = re.search(r"xxx=\s*(\d+) to (\d+)", readme).groups()
print("  PNG image counts mentioned in README:", R["readme_png_counts"])
print("  license:", R["readme_license"], "| calibration temp range in README:",
      R["readme_cal_temp_range"])

# ---------------------------------------------------------------- 2. DoE CSV
section("2. 01_Doc_DoE.csv (Design of Experiments)")
t = time.time()
doe = pd.read_csv(io.BytesIO(get_bytes("01_Documentation/01_Doc_DOE/01_Doc_DoE.csv")),
                  encoding="utf-8-sig")
tick("read 01_Doc_DoE.csv", t)
R["doe_columns"] = doe.columns.tolist()
R["doe_rows"] = len(doe)
R["doe_sample_nr_unique"] = int(doe["Sampel nr."].nunique())
R["doe_levels"] = {c: sorted(doe[c].unique().tolist()) for c in
                   ["Length (mm)", "Fan Speed (%)", "Print Speed (mm/s)", "Layer Height (mm)"]}
param_cols = ["Length (mm)", "Fan Speed (%)", "Print Speed (mm/s)", "Layer Height (mm)"]
R["doe_unique_combos"] = int(doe.groupby(param_cols).ngroups)
R["doe_gsd_arithmetic"] = 8 * 8 * 4 * 4 // 4
R["doe_level_balance"] = {c: doe[c].value_counts().sort_index().to_dict() for c in param_cols}
R["doe_speed_levels_are_linspace"] = bool(
    np.allclose(R["doe_levels"]["Print Speed (mm/s)"], np.round(np.linspace(20, 140, 8))))
R["doe_fan_levels_are_linspace"] = bool(
    np.allclose(R["doe_levels"]["Fan Speed (%)"], np.round(np.linspace(0, 100, 8))))
R["doe_prefix_matches_length"] = int((doe[".gcode file name"].str.extract(r"SW([\d.]+)_")[0]
                                       .astype(float) == doe["Length (mm)"]).sum())
R["doe_sample_equals_gcode_num"] = int((doe["Sampel nr."]
                                        == doe[".gcode file name"].str.extract(r"_(\d{3})$")[0]
                                        .astype(int)).sum())
print("  columns:", R["doe_columns"])
print("  rows:", R["doe_rows"], "| unique sample nrs:", R["doe_sample_nr_unique"])
print("  levels:", {k: v for k, v in R["doe_levels"].items()})
print("  unique 4-param combos:", R["doe_unique_combos"], "| 8*8*4*4/4 =", R["doe_gsd_arithmetic"])
print("  prefix==Length rows:", R["doe_prefix_matches_length"], "/ 256 |",
      "sample==gcode# rows:", R["doe_sample_equals_gcode_num"], "/ 256")

# ---------------------------------------------------------------- 3. Overview xlsx
section("3. 04_Res_Overview.xlsx (labels, votes, measurements)")
t = time.time()
ov = pd.read_excel(io.BytesIO(get_bytes("04_Results/04_Res_Overview.xlsx")),
                   sheet_name="Tabelle1")
tick("read 04_Res_Overview.xlsx", t)
R["ov_sheet"] = "Tabelle1"
R["ov_columns"] = ov.columns.tolist()
R["ov_rows"] = len(ov)
R["ov_sample_range"] = [int(ov["Sample nr."].min()), int(ov["Sample nr."].max()),
                        int(ov["Sample nr."].nunique())]
cls_counts = ov["Classification"].value_counts().to_dict()
R["class_counts"] = cls_counts
print("  shape:", ov.shape, "| sample nr:", R["ov_sample_range"])
print("  classification counts:", cls_counts)

votes = ov[["Failure votes", "Transition votes", "Success votes"]].to_numpy(int)
R["vote_sum_per_row_unique"] = sorted(set(votes.sum(axis=1).tolist()))
ties = (votes == 1).all(axis=1)
R["tie_rows"] = int(ties.sum())
R["tie_classifications"] = ov.loc[ties, "Classification"].value_counts().to_dict()
print("  rows with vote sum != 3:", R["vote_sum_per_row_unique"],
      "| (1,1,1) tie rows:", R["tie_rows"], "-> classified:", R["tie_classifications"])

# majority vote (ties -> Transition) consistency
def majority(r):
    v = {"Failure": r["Failure votes"], "Transition": r["Transition votes"],
         "Success": r["Success votes"]}
    m = max(v.values())
    w = [c for c, x in v.items() if x == m]
    return w[0] if len(w) == 1 else "Transition"


pred = ov.apply(majority, axis=1)
R["majority_matches_classification"] = bool((pred == ov["Classification"]).all())
print("  final label == majority vote (tie->Transition) for all rows:",
      R["majority_matches_classification"])

# Fleiss' kappa from the N x k count matrix (3 raters, 3 categories)
N, k = len(ov), 3
M = votes.astype(float)
P_i = ((M ** 2).sum(axis=1) - k) / (k * (k - 1))
Pbar = P_i.mean()
p_j = M.sum(axis=0) / (N * k)
Pe = float((p_j ** 2).sum())
kappa = (Pbar - Pe) / (1 - Pe)
R["fleiss_kappa"] = float(kappa)
R["fleiss_Pbar"] = float(Pbar)
R["fleiss_Pe"] = Pe
R["category_vote_shares_F_T_S"] = p_j.tolist()
print(f"  Fleiss' kappa = {kappa:.4f} (Pbar={Pbar:.4f}, Pe={Pe:.4f}), "
      f"vote shares F/T/S = {np.round(p_j,4).tolist()}")

# unanimity per class (all 3 experts agree with the final class)
uni = {}
for cls, col in [("Failure", "Failure votes"), ("Transition", "Transition votes"),
                 ("Success", "Success votes")]:
    sub = ov[ov["Classification"] == cls]
    u = int((sub[col] == 3).sum())
    uni[cls] = {"unanimous": u, "n_class": len(sub),
                "pct": round(100.0 * u / len(sub), 1)}
    # variant denominators that reproduce the paper's numbers
uni["Transition_excl_ties"] = round(100.0 * uni["Transition"]["unanimous"]
                                     / (uni["Transition"]["n_class"] - R["tie_rows"]), 1)
uni["Success_incl_ties"] = round(100.0 * uni["Success"]["unanimous"]
                                 / (uni["Success"]["n_class"] + R["tie_rows"]), 1)
R["unanimity"] = uni
print("  unanimity (share of class with 3/3 votes):", uni)

# measurements: paper says unmeasurable points were set to "null"
meas_cols = ["Weight", "Thickness1", "Thickness2", "Thickness3", "LengthA", "LengthB", "LengthC"]
R["ov_nulls"] = {c: int(ov[c].isna().sum()) for c in meas_cols}
zero_cells = {c: int((ov[c] == 0).sum()) for c in meas_cols}
R["ov_zero_cells"] = zero_cells
R["zero_cells_classes"] = {
    c: ov.loc[ov[c] == 0, "Classification"].value_counts().to_dict() for c in meas_cols if (ov[c] == 0).any()}
R["room_temp_range"] = [float(ov["Room Temperature"].min()), float(ov["Room Temperature"].max())]
R["weight_range_g"] = [float(ov["Weight"].min()), float(ov["Weight"].max())]
print("  NaN cells per measurement column:", R["ov_nulls"])
print("  zero cells per measurement column:", zero_cells,
      "classes:", R["zero_cells_classes"])
print("  room temperature range:", R["room_temp_range"], "| weight range:", R["weight_range_g"])

# overview vs DoE parameters
m = ov.merge(doe, left_on="Sample nr.", right_on="Sampel nr.")
param_ok = ((m["Length"] == m["Length (mm)"]) & (m["Print Speed"] == m["Print Speed (mm/s)"])
            & (m["Fan Speed"] == m["Fan Speed (%)"])
            & (m["Layer Thickness"] == m["Layer Height (mm)"]))
R["ov_vs_doe_param_match"] = int(param_ok.sum())
bad = m[~param_ok]
R["ov_vs_doe_mismatches"] = bad[["Sample nr.", "Length", "Length (mm)",
                                  ".gcode file name"]].to_dict("records")
print("  overview vs DoE parameter match:", R["ov_vs_doe_param_match"], "/", len(m),
      "| mismatches:", R["ov_vs_doe_mismatches"])

# sample 226 row (the print the paper discusses)
r226 = ov[ov["Sample nr."] == 226].iloc[0]
R["sample_226"] = {c: (None if pd.isna(r226[c]) else r226[c]) for c in ov.columns}
d226 = doe[doe["Sampel nr."] == 226].iloc[0]
R["sample_226_doe"] = {c: d226[c] for c in doe.columns}
print("  sample 226 overview:", {k: R["sample_226"][k] for k in
      ["Length", "Print Speed", "Fan Speed", "Layer Thickness", "Room Temperature",
       "Weight", "Failure votes", "Transition votes", "Success votes", "Classification"]})
print("  sample 226 DoE:", R["sample_226_doe"])

# ---------------------------------------------------------------- 4. Emissivity calibration
section("4. 01_Doc_Calibration/*.dat + 01_Doc_Cal_Result.xlsx")
t = time.time()
cal = {}
for r in rows:
    p = r["path"]
    if p.startswith("01_Documentation/01_Doc_Calibration/") and p.endswith(".dat"):
        mm = re.match(r".*01_Doc_Cal_(\d+)_([01]\.[0-9])\.dat$", p)
        set_t, eps = int(mm.group(1)), float(mm.group(2))
        txt = cr.read_bytes(r["tag"]).decode("utf-8", "replace")
        vals, res = [], None
        for line in txt.splitlines():
            if line.startswith("Resolution:"):
                res = float(line.split(",")[1])
            vm = re.match(r"^\d{2}:\d{2}:\d{2}\.\d+,(-?[\d.]+),?\s*$", line)
            if vm:
                vals.append(float(vm.group(1)))
        cal[(set_t, eps)] = (np.array(vals), res)
tick("read 40 calibration .dat files", t)
temps = sorted({k[0] for k in cal})
epss = sorted({k[1] for k in cal})
R["cal_set_temps"] = temps
R["cal_emissivities"] = epss
R["cal_frame_counts"] = {f"{k[0]}_{k[1]}": len(cal[k][0]) for k in sorted(cal)}
R["cal_resolutions"] = sorted({cal[k][1] for k in cal})
R["cal_n_frames_min_max"] = [min(len(cal[k][0]) for k in cal), max(len(cal[k][0]) for k in cal)]
print("  set temps:", temps, "| emissivities:", epss)
print("  frames per file: min %d max %d | resolutions: %s"
      % (R["cal_n_frames_min_max"][0], R["cal_n_frames_min_max"][1], R["cal_resolutions"]))
means = {k: float(cal[k][0].mean()) for k in cal}
R["cal_means"] = {f"{k[0]}_{k[1]}": round(v, 4) for k, v in means.items()}
xs, ys = [], []
for e in epss:
    errs = [means[(tt, e)] - tt for tt in temps]
    xs.append(e)
    ys.append(float(np.mean(errs)))
xs = np.array(xs); ys = np.array(ys)
A = np.vstack([xs, np.ones_like(xs)]).T
slope, intercept = np.linalg.lstsq(A, ys, rcond=None)[0]
r2 = 1 - float(np.sum((ys - (slope * xs + intercept)) ** 2) / np.sum((ys - ys.mean()) ** 2))
eps_cal = -intercept / slope
R["cal_fit_dat"] = {"slope": round(float(slope), 4), "intercept": round(float(intercept), 4),
                    "R2": round(r2, 4), "eps_cal": round(float(eps_cal), 5),
                    "avg_error_per_eps": {str(e): round(float(y), 4) for e, y in zip(xs, ys)}}
print("  fit from 40 .dat means (avg error vs emissivity, 4 pts):")
print("    y = %.4f x + %.4f, R2 = %.4f, root eps_cal = %.5f" % (slope, intercept, r2, eps_cal))
# per-set-temp trend of the error (paper: 'no significant temperature-dependent trend')
trend = {}
for e in epss:
    tt = np.array(temps, float)
    ee = np.array([means[(x, e)] - x for x in temps])
    sl, ic = np.linalg.lstsq(np.vstack([tt, np.ones_like(tt)]).T, ee, rcond=None)[0]
    trend[str(e)] = round(float(sl), 4)
R["cal_error_vs_temp_slope_per_eps"] = trend
print("  error-vs-set-temperature slope per emissivity:", trend)
# anomaly: 100 C / 0.9
R["cal_100_0.9_mean"] = round(means[(100, 0.9)], 3)
print("  mean of 01_Doc_Cal_100_0.9.dat = %.3f C (set 100; neighbours: 0.7->%.1f, 0.8->%.1f)"
      % (means[(100, 0.9)], means[(100, 0.7)], means[(100, 0.8)]))

t = time.time()
calx = pd.read_excel(io.BytesIO(get_bytes(
    "01_Documentation/01_Doc_Calibration/01_Doc_Cal_Result.xlsx")),
    sheet_name="Tabelle1", header=None)
tick("read 01_Doc_Cal_Result.xlsx", t)
err_blk = calx.iloc[25:35, 9:13].apply(pd.to_numeric, errors="coerce")
avg_x = err_blk.mean().values
slx, icx = np.linalg.lstsq(A, avg_x, rcond=None)[0]
r2x = 1 - float(np.sum((avg_x - (slx * xs + icx)) ** 2) / np.sum((avg_x - avg_x.mean()) ** 2))
R["cal_fit_workbook"] = {"slope": round(float(slx), 4), "intercept": round(float(icx), 4),
                         "R2": round(r2x, 4), "eps_cal": round(float(-icx / slx), 5)}
R["cal_workbook_cell_eps_error0"] = 0.793687  # cell next to 'Emissivity with error = 0'
print("  workbook (Cal_Result Tabelle1 error block) fit: y = %.4f x + %.4f, R2=%.4f, root=%.5f"
      % (slx, icx, r2x, -icx / slx))

# ---------------------------------------------------------------- 5. CAD STLs
section("5. 01_Doc_CAD/*.stl (geometry)")
t = time.time()
stl = {}
for L in ["10", "12.5", "15", "20"]:
    b = get_bytes(f"01_Documentation/01_Doc_CAD/01_Doc_CAD_{L}.stl")
    n = struct.unpack("<I", b[80:84])[0]
    V = np.empty((n * 3, 3))
    for i in range(n):
        off = 84 + i * 50
        V[i * 3:i * 3 + 3, :] = np.array(struct.unpack("<9f", b[off + 12:off + 48])).reshape(3, 3)
    stl[L] = {"triangles": n,
              "bbox_min": V.min(axis=0).round(4).tolist(),
              "bbox_max": V.max(axis=0).round(4).tolist(),
              "size": (V.max(axis=0) - V.min(axis=0)).round(4).tolist()}
tick("read 4 STL files", t)
R["stl"] = stl
for L, v in stl.items():
    print(f"  CAD_{L}: {v['triangles']} tris, size (x,y,z) = {v['size']}")

# ---------------------------------------------------------------- 6. G-code
section("6. 02_G-code.zip members (slicer settings + per-print DoE params)")
t = time.time()
gc = [r for r in rows if r["path"].startswith("02_G-code.zip/") and r["path"].endswith(".gcode")]
mf = [r for r in rows if r["path"].endswith(".3mf")][0]
R["gcode_member_count"] = len(gc)
names = [r["path"].split("/")[-1] for r in gc]
R["gcode_odd_names"] = [n for n in names if not re.fullmatch(
    r"02_Gcode_SW(10|12\.5|15|20)_\d{3}\.gcode", n)]
print("  gcode members:", len(gc), "| non-standard names:", R["gcode_odd_names"])

# 3mf slicer settings (Table 1 of the paper)
z = zipfile.ZipFile(io.BytesIO(cr.read_bytes(mf["tag"])))
cfg = z.read("Metadata/Slic3r_PE.config").decode("utf-8", "replace")
sett = dict(re.findall(r"; ([\w\[\]]+) = (.*)", cfg))
R["3mf_settings"] = {k: sett.get(k) for k in
                     ["nozzle_diameter", "bed_temperature", "first_layer_temperature",
                      "first_layer_bed_temperature", "first_layer_height", "layer_height",
                      "brim_width", "skirt_distance", "skirt_height", "skirts",
                      "disable_fan_first_layers", "perimeter_speed", "travel_speed"]}
print("  3mf settings:", R["3mf_settings"])
m3 = z.read("3D/3dmodel.model").decode("utf-8", "replace")
V = np.array(re.findall(r'<vertex x="(-?[\d.eE+]+)" y="(-?[\d.eE+]+)" z="(-?[\d.eE+]+)"', m3), float)
R["3mf_model_size"] = (V.max(axis=0) - V.min(axis=0)).round(4).tolist()
print("  3mf embedded model size:", R["3mf_model_size"])

# per-file scan
recs = []
for r in gc:
    name = r["path"].split("/")[-1]
    txt = cr.read_bytes(r["tag"]).decode("utf-8", "replace")
    m104 = set(re.findall(r"M104 S(\d+)", txt))
    m140 = set(re.findall(r"M140 S(\d+)", txt))
    noz = set(re.findall(r"M862\.1 P([\d.]+)", txt))
    z0 = re.search(r"G1 Z([\d.]+) F720", txt)
    hlist = [float(h) for h in re.findall(r";HEIGHT:([\d.]+)", txt)]
    layer_h = round(max(set(hlist), key=hlist.count), 3) if hlist else None
    obj = re.search(r"printing object (\S+?) id:", txt)
    F = None
    pspeeds = set()
    for line in txt.splitlines():
        if line.startswith(";"):
            continue
        gm = re.match(r"G[01]\s+(.*)", line)
        if not gm:
            continue
        body = gm.group(1)
        fm = re.search(r"F(\d+)", body)
        if fm:
            F = int(fm.group(1))
        if ("X" in body and "Y" in body and re.search(r"E[\d.]", body)
                and not re.search(r"E-", body) and F):
            pspeeds.add(F / 60.0)
    fan = max([int(s) for s in re.findall(r"M106 S(\d+)", txt)], default=None)
    fan_set = sorted({round(int(s) / 2.55) for s in re.findall(r"M106 S(\d+)", txt)})
    # fan off during first layer? position of first M106 vs first LAYER_CHANGE
    first_m106 = txt.find("M106")
    first_lc = txt.find(";LAYER_CHANGE")
    fan_first_layer = (first_m106 != -1 and first_lc != -1 and first_m106 < first_lc)
    # external perimeter X span (wall length) and layer-1 skirt/brim section
    parts = re.split(r";TYPE:(\S+)", txt)
    xs_ext = []
    n_skirt_brim_sections = 0
    for i in range(1, len(parts), 2):
        if parts[i].startswith("External"):
            for mm in re.finditer(r"^G1 X(-?[\d.]+) Y(-?[\d.]+)", parts[i + 1], re.M):
                xs_ext.append(float(mm.group(1)))
        if parts[i].startswith("Skirt/Brim"):
            n_skirt_brim_sections += 1
    recs.append(dict(name=name, m104=m104, m140=m140, noz=noz,
                     z0=float(z0.group(1)) if z0 else None, layer_h=layer_h,
                     obj=obj.group(1) if obj else None,
                     pspeed=max(pspeeds) if pspeeds else None,
                     fanS=fan, fan_pct=0 if fan is None else round(fan / 2.55),
                     fan_set=fan_set,
                     fan_first_layer=fan_first_layer,
                     xspan=round(max(xs_ext) - min(xs_ext), 3) if xs_ext else None,
                     skirt_brim_sections=n_skirt_brim_sections))
tick(f"read+scan {len(gc)} gcode members", t)
gdf = pd.DataFrame(recs)
R["gcode_M104_unique"] = sorted(set(tuple(sorted(x)) for x in gdf["m104"]))
R["gcode_M140_unique"] = sorted(set(tuple(sorted(x)) for x in gdf["m140"]))
R["gcode_nozzle_unique"] = sorted(set(tuple(sorted(x)) for x in gdf["noz"]))
R["gcode_first_Z_unique"] = sorted(set(gdf["z0"]))
R["gcode_layer_heights"] = sorted(set(gdf["layer_h"].dropna()))
R["gcode_objects"] = sorted(set(gdf["obj"]))
R["gcode_skirt_brim_sections_dist"] = {int(k): int(v) for k, v in
                                       gdf["skirt_brim_sections"].value_counts().items()}
R["gcode_fan_first_layer_count"] = int(gdf["fan_first_layer"].sum())
print("  M104:", R["gcode_M104_unique"], "| M140:", R["gcode_M140_unique"],
      "| nozzle:", R["gcode_nozzle_unique"], "| first Z:", R["gcode_first_Z_unique"])
print("  layer heights:", R["gcode_layer_heights"], "| objects:", R["gcode_objects"])
print("  Skirt/Brim sections per file:", R["gcode_skirt_brim_sections_dist"],
      "| files with M106 before first LAYER_CHANGE:", R["gcode_fan_first_layer_count"])

# map files to samples by number, cross-check DoE params
gdf["num"] = gdf["name"].str.extract(r"_(\d{3})(?:_t1)?\.gcode$")[0].astype(int)
gdf["prefix"] = gdf["name"].str.extract(r"SW([\d.]+)_")[0].astype(float)
mm = gdf.merge(doe, left_on="num", right_on="Sampel nr.", how="inner")
R["gcode_doe_merged"] = len(mm)
R["layer_match"] = int((mm["layer_h"] == mm["Layer Height (mm)"]).sum())
R["fan_match"] = int((mm["fan_pct"] == mm["Fan Speed (%)"]).sum())
R["fan_match_in_set"] = int(mm.apply(
    lambda r: r["Fan Speed (%)"] in r["fan_set"] or (r["Fan Speed (%)"] == 0 and not r["fan_set"]),
    axis=1).sum())
levels = sorted(doe["Print Speed (mm/s)"].unique())
mm["ps_closest"] = mm["pspeed"].apply(lambda p: min(levels, key=lambda l: abs(l - p)))
mm["ps_diff"] = (mm["ps_closest"] - mm["pspeed"]).abs()
R["speed_exact_match"] = int((mm["pspeed"] == mm["Print Speed (mm/s)"]).sum())
R["speed_within_1"] = int((mm["ps_diff"] <= 1.0).sum())
R["speed_within_1p5"] = int((mm["ps_diff"] <= 1.5).sum())
mm["wall_len"] = mm["xspan"] + 0.4
R["length_match_xspan"] = int((np.isclose(mm["wall_len"], mm["Length (mm)"])).sum())
print("  layer height matches DoE:", R["layer_match"], "/", len(mm),
      "| fan % (max M106) matches DoE:", R["fan_match"], "/", len(mm),
      "| DoE fan in file's M106 set:", R["fan_match_in_set"], "/", len(mm))
print("  print speed exact:", R["speed_exact_match"], "| within 1 mm/s:",
      R["speed_within_1"], "| within 1.5 mm/s:", R["speed_within_1p5"],
      "| wall length (X span + 0.4) matches DoE:", R["length_match_xspan"], "/", len(mm))
badlen = mm[~np.isclose(mm["wall_len"], mm["Length (mm)"])]
if len(badlen):
    print("  length mismatches:", badlen[["name", "xspan", "Length (mm)"]].to_string())
R["fan_mismatches"] = mm[mm["fan_pct"] != mm["Fan Speed (%)"]][
    ["name", "fan_pct", "Fan Speed (%)"]].to_dict("records")
R["speed_mismatches"] = mm[mm["ps_diff"] > 1.5][
    ["name", "pspeed", "Print Speed (mm/s)"]].to_dict("records")
if R["fan_mismatches"]:
    print("  fan mismatches:", R["fan_mismatches"][:10])
if R["speed_mismatches"]:
    print("  speed mismatches (>1.5 mm/s):", R["speed_mismatches"][:10])

# name mismatches vs DoE
doe_names = set(doe[".gcode file name"] + ".gcode")
R["gcode_names_missing_from_zip"] = sorted(doe_names - set(names))
R["gcode_names_extra_in_zip"] = sorted(set(names) - doe_names)
print("  DoE-referenced names absent from zip:", len(R["gcode_names_missing_from_zip"]),
      R["gcode_names_missing_from_zip"][:3], "...")
print("  zip names not referenced by DoE:", len(R["gcode_names_extra_in_zip"]),
      R["gcode_names_extra_in_zip"][:3], "...")
# content of the 39 misnamed files: X span
mis39 = gdf[gdf["name"].str.match(r"02_Gcode_SW10_0(6[5-9]|[7-9]\d|10[0-3])\.gcode")]
R["misnamed_39_xspans"] = sorted(set(mis39["xspan"]))
print("  X spans of the 39 SW10_065..103 files (name says 10 mm):", R["misnamed_39_xspans"])
# duplicate _t1
import hashlib
h = {}
for r in gc:
    n = r["path"].split("/")[-1]
    if n.startswith("02_Gcode_SW10_057"):
        b = cr.read_bytes(r["tag"])
        h[n] = hashlib.md5(b).hexdigest()
R["sw10_057_duplicate"] = len(set(h.values())) == 1 and len(h) == 2
print("  SW10_057.gcode vs SW10_057_t1.gcode identical:", R["sw10_057_duplicate"], h)

# ---------------------------------------------------------------- 7. Print 226 HDF5
section("7. 03_Raw_IR_Data_226.h5 / temperature (print 226)")
t = time.time()
H5TAG = "abts/03_Raw_IR_Data/03_Raw_IR_Data_226.h5/temperature"
a = cr.read_array(H5TAG)
t_read = time.time() - t
tick("read_array(print 226 temperature)", t)
R["h5_shape"] = list(a.shape)
R["h5_dtype"] = str(a.dtype)
R["h5_bytes_GB"] = round(a.nbytes / 1e9, 3)
R["h5_manifest_file_bytes"] = next(r["size"] for r in rows
                                   if r["path"] == "03_Raw_IR_Data/03_Raw_IR_Data_226.h5")
print(f"  shape {a.shape} dtype {a.dtype} = {a.nbytes/1e9:.2f} GB; "
      f"RDR file size {R['h5_manifest_file_bytes']} bytes "
      f"({R['h5_manifest_file_bytes']/1e9:.3f} GB)")
R["h5_read_seconds"] = round(t_read, 2)
n = a.shape[0]
t = time.time()
nanfrac = np.empty(n)
gmin, gmax = np.inf, -np.inf
gsum, gcnt = 0.0, 0
over250 = 0
B = 64
for i in range(0, n, B):
    blk = a[i:i + B]
    m = blk.shape[0]
    flat = blk.reshape(m, -1)
    nanfrac[i:i + m] = np.isnan(flat).mean(axis=1)
    fin = np.isfinite(flat)
    gmin = min(gmin, np.nanmin(blk))
    gmax = max(gmax, np.nanmax(blk))
    gsum += float(np.nansum(blk))
    gcnt += int(fin.sum())
    over250 += int((flat[fin] > 250).sum())
tick("per-frame NaN/range scan", t)
allnan = np.where(nanfrac == 1.0)[0]
partnan = np.where((nanfrac > 0) & (nanfrac < 1))[0]
valid = np.where(nanfrac == 0)[0]
R["h5_n_frames"] = n
R["h5_all_nan_frames"] = {"count": int(len(allnan)),
                          "first_0based": int(allnan.min()) if len(allnan) else None,
                          "last_0based": int(allnan.max()) if len(allnan) else None,
                          "first_1based": int(allnan.min() + 1) if len(allnan) else None,
                          "last_1based": int(allnan.max() + 1) if len(allnan) else None,
                          "contiguous": bool(len(allnan) == 0 or
                                             allnan.max() - allnan.min() + 1 == len(allnan))}
R["h5_partial_nan_frames"] = int(len(partnan))
R["h5_valid_frames"] = int(len(valid))
R["h5_temp_range_valid"] = [float(gmin), float(gmax)]
R["h5_temp_mean_valid"] = float(gsum / gcnt)
R["h5_pixels_over_250C"] = over250
R["h5_duration_s_at_32Hz"] = n / 32.0
print(f"  frames: {n} = {n/32:.2f} s at 32 Hz")
print(f"  all-NaN frames: {len(allnan)} at 1-based f_{allnan.min()+1}..f_{allnan.max()+1}"
      if len(allnan) else "  no all-NaN frames")
print(f"  partially-NaN frames: {len(partnan)} | fully valid frames: {len(valid)}")
print(f"  valid temperature range: {gmin:.2f}..{gmax:.2f} C, mean {gsum/gcnt:.2f} C, "
      f"pixels >250 C: {over250}")

# ---------------------------------------------------------------- 8. Arithmetic dataset totals
section("8. Dataset-size arithmetic (paper abstract)")
R["frames_total_over_32Hz_seconds"] = 778065 / 32.0
secs = 778065 / 32.0
R["frames_total_hms"] = "%dh %dm %.1fs" % (int(secs // 3600), int(secs % 3600 // 60), secs % 60)
R["png_1Hz_seconds"] = 24361 / 1.0
print(f"  778,065 frames / 32 Hz = {778065/32:.1f} s = {R['frames_total_hms']}"
      " (paper: 6 h 45 min)")
print(f"  24,361 PNG at 1 Hz = {24361} s = {24361/3600:.2f} h")

# ---------------------------------------------------------------- dump
R["timings_s"] = TIMES
R["total_runtime_s"] = round(time.time() - T0, 2)
with open(os.path.join(HERE, "results.json"), "w") as f:
    json.dump(R, f, indent=2, default=str)
print(f"\nTotal runtime {R['total_runtime_s']} s. Results written to results.json")
print("Timings:", TIMES)
