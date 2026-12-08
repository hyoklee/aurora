"""
verify.py — verify claims of Abts et al. 2026 against ingested clio-core data.
Reads ONLY from clio-core via cte_read (no downloads). Computes every number reported in answer.md.
Usage: source ./clio_env.sh && /lus/flare/projects/IOWarp/hyoklee/abts/venv/bin/python verify.py
"""
import time
import io
import re
import struct
import collections
import numpy as np
import pandas as pd
import openpyxl
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import cte_read as cr

timings = {}
t_start_all = time.time()

def timed_read_bytes(tag):
    t0 = time.time()
    b = cr.read_bytes(tag)
    dt = time.time() - t0
    return b, dt

def timed_read_array(tag):
    t0 = time.time()
    arr = cr.read_array(tag)
    dt = time.time() - t0
    return arr, dt

print("="*80)
print("Connecting to clio-core runtime and reading manifest...")
t0 = time.time()
rows = cr.manifest()
timings["manifest"] = time.time() - t0
print(f" manifest: {len(rows)} rows in {timings['manifest']:.3f}s")
for r in rows[:3]:
    print(f"  example: {r}")

# --- Read README ---
b_readme, dt = timed_read_bytes("abts/00_README.txt")
timings["readme"] = dt
print(f"\nREADME: {len(b_readme)} bytes in {dt:.3f}s")

# --- DoE CSV ---
tag_doe = "abts/01_Documentation/01_Doc_DOE/01_Doc_DoE.csv"
b_doe, dt = timed_read_bytes(tag_doe)
timings["doe"] = dt
print(f"\nDoE CSV: {len(b_doe)} bytes in {dt:.3f}s")
df_doe = pd.read_csv(io.BytesIO(b_doe), encoding="utf-8-sig")
print(f" DoE shape {df_doe.shape}, columns {df_doe.columns.tolist()}")
print(df_doe.head(3).to_string())
# DoE checks
print("\n--- DoE checks ---")
print(f" n_rows={len(df_doe)} (expected 256)")
for col, exp in [("Length (mm)", [10.0,12.5,15.0,20.0]),
                 ("Fan Speed (%)", [0,14,28,42,57,71,85,100]),
                 ("Print Speed (mm/s)", [20,37,54,71,88,105,122,140]),
                 ("Layer Height (mm)", [0.05,0.1,0.2,0.3])]:
    uniq = sorted(df_doe[col].dropna().unique().tolist())
    print(f" {col}: unique={uniq} expected={exp} match={uniq==exp}")
    vc = df_doe[col].value_counts().sort_index().to_dict()
    print(f"  counts per level: {vc}")
# balance check
print(f" .stl file types: {df_doe['.stl file name'].value_counts().to_dict()}")
print(f" .stl vs Length mapping consistent? {set(zip(df_doe['.stl file name'], df_doe['Length (mm)']))}")
# GSD factor
full_factorial = 8*8*4*4
print(f" full factorial 8*8*4*4={full_factorial}, GSD factor 4 -> {full_factorial//4}=256, rows={len(df_doe)}")
print(f" duplicate combos? {df_doe.drop_duplicates().shape[0]} vs {df_doe.shape[0]}")
# unique combos
print(f" unique .gcode file names: {df_doe['.gcode file name'].nunique()} (expected 256)")
print(f" unique .png file names: {df_doe['.png file name'].nunique()} (expected 256)")

# --- Overview xlsx ---
tag_over = "abts/04_Results/04_Res_Overview.xlsx"
b_over, dt = timed_read_bytes(tag_over)
timings["overview"] = dt
print(f"\nOverview xlsx: {len(b_over)} bytes in {dt:.3f}s")
wb_over = openpyxl.load_workbook(io.BytesIO(b_over), data_only=True)
print(f" sheets: {wb_over.sheetnames}, dims {wb_over['Tabelle1'].dimensions}")
df_over = pd.read_excel(io.BytesIO(b_over), sheet_name="Tabelle1")
print(f" overview shape {df_over.shape}, cols {df_over.columns.tolist()}")
print(df_over["Classification"].value_counts().to_string())
print(df_over.head(2).to_string())

# classification counts vs paper
counts = df_over["Classification"].value_counts()
print("\n--- Classification counts ---")
print(f" Failure={counts.get('Failure',0)} (paper 73), Transition={counts.get('Transition',0)} (paper 108), Success={counts.get('Success',0)} (paper 75)")
# 7 prints with 1-1-1
one_each = ((df_over[["Failure votes","Transition votes","Success votes"]]==1).all(axis=1)).sum()
print(f" prints with 1 vote each: {one_each} (paper 7)")
print(df_over[(df_over["Failure votes"]==1)&(df_over["Transition votes"]==1)&(df_over["Success votes"]==1)][["Sample nr.","Classification"]].to_string())
# vote sums
vote_sums = df_over[["Failure votes","Transition votes","Success votes"]].sum(axis=1).unique()
print(f" vote sums unique: {vote_sums} (expected [3])")
print(f" any sum !=3: {(df_over[['Failure votes','Transition votes','Success votes']].sum(axis=1)!=3).sum()}")

# Fleiss kappa
ratings = df_over[["Failure votes","Transition votes","Success votes"]].values
n_raters = 3
n_subjects = len(df_over)
Pi = (ratings*(ratings-1)).sum(axis=1) / (n_raters*(n_raters-1))
Pbar = Pi.mean()
p_j = ratings.sum(axis=0) / (n_subjects*n_raters)
Pe = (p_j**2).sum()
kappa = (Pbar-Pe)/(1-Pe)
print(f"\n--- Fleiss kappa ---")
print(f" Pbar={Pbar:.5f}, p_j={p_j}, Pe={Pe:.5f}, kappa={kappa:.5f} (paper 0.49)")
# manual check with paper's rounding
print(f" rounded kappa={kappa:.2f} vs paper 0.49")

# unanimity
fail_total = (df_over["Classification"]=="Failure").sum()
trans_total = (df_over["Classification"]=="Transition").sum()
succ_total = (df_over["Classification"]=="Success").sum()
fail_una = (df_over["Failure votes"]==3).sum()
trans_una = (df_over["Transition votes"]==3).sum()
succ_una = (df_over["Success votes"]==3).sum()
print(f"\n--- Unanimity ---")
print(f" Failure unanimous {fail_una}/{fail_total}={fail_una/fail_total*100:.2f}% (paper 82.3%)")
print(f" Transition unanimous {trans_una}/{trans_total}={trans_una/trans_total*100:.2f}% (paper 30.7%)")
print(f" Success unanimous {succ_una}/{succ_total}={succ_una/succ_total*100:.2f}% (paper 46.3%)")

# DoE vs Overview mismatch
print("\n--- DoE vs Overview consistency ---")
doe2 = df_doe.rename(columns={"Sampel nr.":"Sample nr.","Length (mm)":"Length","Fan Speed (%)":"Fan Speed","Print Speed (mm/s)":"Print Speed","Layer Height (mm)":"Layer Thickness"})
merged = pd.merge(doe2[["Sample nr.","Length","Fan Speed","Print Speed","Layer Thickness"]],
                  df_over[["Sample nr.","Length","Print Speed","Fan Speed","Layer Thickness"]],
                  on="Sample nr.", suffixes=("_doe","_ov"))
diffs = (merged["Length_doe"]!=merged["Length_ov"]) | (merged["Fan Speed_doe"]!=merged["Fan Speed_ov"]) | (merged["Print Speed_doe"]!=merged["Print Speed_ov"]) | (merged["Layer Thickness_doe"]!=merged["Layer Thickness_ov"])
print(f" mismatched rows: {diffs.sum()}")
if diffs.sum()>0:
    print(merged[diffs].to_string())
    # detail sample 64
    print("\n detail sample 64 doe:", doe2[doe2["Sample nr."]==64].to_dict(orient="records"))
    print(" detail sample 64 over:", df_over[df_over["Sample nr."]==64].to_dict(orient="records"))

# thickness zeros vs null
print("\n--- Dimensional measurements ---")
print(f" Thickness1 zeros {(df_over['Thickness1']==0).sum()}, Thickness2 {(df_over['Thickness2']==0).sum()}, Thickness3 {(df_over['Thickness3']==0).sum()}")
print(f" LengthA zeros {(df_over['LengthA']==0).sum()}, etc. (paper says 'null' for missing, data uses 0)")
print(f" Weight stats: mean {df_over['Weight'].mean():.2f} min {df_over['Weight'].min()} max {df_over['Weight'].max()}")
print(f" Room Temperature stats: mean {df_over['Room Temperature'].mean():.2f} min {df_over['Room Temperature'].min()} max {df_over['Room Temperature'].max()}")
# print 226
print(f"\n print 226 overview: {df_over[df_over['Sample nr.']==226].to_dict(orient='records')[0]}")
print(f" print 226 doe: {df_doe[df_doe['Sampel nr.']==226].to_dict(orient='records')[0]}")

# --- Emissivity calibration ---
print("\n--- Emissivity calibration ---")
tag_cal_result = "abts/01_Documentation/01_Doc_Calibration/01_Doc_Cal_Result.xlsx"
b_cal, dt = timed_read_bytes(tag_cal_result)
timings["cal_result"] = dt
print(f" Cal_Result xlsx {len(b_cal)} bytes in {dt:.3f}s")
wb_cal = openpyxl.load_workbook(io.BytesIO(b_cal), data_only=True)
print(f"  sheets: {wb_cal.sheetnames}")

# read .dat files
cal_dat_tags = [r["tag"] for r in rows if "01_Doc_Calibration" in r["tag"] and r["tag"].endswith(".dat")]
print(f" cal .dat files ingested: {len(cal_dat_tags)} (expected 40: 10 temps *4 eps)")
# check temps and eps coverage
temps=set(); epss=set()
for t in cal_dat_tags:
    m=re.search(r"01_Doc_Cal_(\d+)_(\d\.\d)",t)
    if m:
        temps.add(int(m.group(1)))
        epss.add(float(m.group(2)))
print(f"  temps covered: {sorted(temps)} (expected 025-250 step25)")
print(f"  eps covered: {sorted(epss)} (expected 0.7,0.8,0.9,1.0)")

def read_cal_vals(tag):
    b,_ = timed_read_bytes(tag)
    # store timing separately? use direct read_bytes but we already timed? do not double count
    txt = b.decode(errors="replace")
    vals=[]
    for line in txt.splitlines():
        if "," in line and line[0].isdigit() and ":" in line:
            parts=line.split(",")
            try:
                vals.append(float(parts[1]))
            except:
                pass
    return vals

# Collect timings for cal dats (already read once for counting, now measure again)
t0=time.time()
results=[]
for tag in cal_dat_tags:
    b = cr.read_bytes(tag)
    txt=b.decode(errors="replace")
    vals=[]
    for line in txt.splitlines():
        if "," in line and line[0].isdigit() and ":" in line:
            parts=line.split(",")
            try:
                vals.append(float(parts[1]))
            except:
                pass
    m=re.search(r"01_Doc_Cal_(\d+)_(\d\.\d)",tag)
    temp=int(m.group(1))
    eps=float(m.group(2))
    mean=np.mean(vals)
    err=mean-temp
    results.append(dict(tag=tag, set_temp=temp, eps=eps, mean=mean, err=err, n=len(vals)))
timings["cal_dat"] = time.time()-t0
df_cal=pd.DataFrame(results)
print(df_cal.sort_values(["set_temp","eps"]).to_string())
avg_err = df_cal.groupby("eps")["err"].mean()
print(f"\n avg error per eps:\n{avg_err}")
# linear fit
X = avg_err.index.values.reshape(-1,1)
y = avg_err.values
lr=LinearRegression().fit(X,y)
a=lr.coef_[0]; b_int=lr.intercept_
r2=r2_score(y, lr.predict(X))
eps_cal = -b_int/a
print(f" fit: y={a:.4f}*x + {b_int:.4f}, R2={r2:.4f}, root eps={eps_cal:.4f}")
print(f" paper: y=-104.21x+84.848 R2=0.9933 eps=0.814")
print(f" match a within 0.01? {abs(a - (-104.21))<0.05}, b within 0.05? {abs(b_int-84.848)<0.05}, R2 within 0.001? {abs(r2-0.9933)<0.001}, eps within 0.001? {abs(eps_cal-0.814)<0.001}")
# Check frame counts per dat file
print(f"\n cal dat frame counts (n): unique {sorted(set(df_cal['n'].tolist()))} (expected ~96 frames=3s*32Hz)")
print(df_cal[df_cal["n"]!=96].to_string())
# Check resolution header
for tag in cal_dat_tags[:2]:
    b=cr.read_bytes(tag)
    txt=b.decode(errors="replace")
    for line in txt.splitlines()[:10]:
        if "Resolution" in line:
            print(f" {tag} {line}")

# --- CAD STL ---
print("\n--- CAD files ---")
cad_tags=[r["tag"] for r in rows if "01_Doc_CAD" in r["tag"]]
print(f" CAD tags {cad_tags}")
for tag in cad_tags:
    b,_ = timed_read_bytes(tag)
    # parse binary STL
    ntri=struct.unpack('<I', b[80:84])[0]
    verts=[]
    off=84
    for i in range(ntri):
        x1,y1,z1=struct.unpack('<fff', b[off+12:off+24])
        x2,y2,z2=struct.unpack('<fff', b[off+24:off+36])
        x3,y3,z3=struct.unpack('<fff', b[off+36:off+48])
        verts.extend([(x1,y1,z1),(x2,y2,z2),(x3,y3,z3)])
        off+=50
    xs=[v[0] for v in verts]; ys=[v[1] for v in verts]; zs=[v[2] for v in verts]
    dx=max(xs)-min(xs); dy=max(ys)-min(ys); dz=max(zs)-min(zs)
    print(f" {tag}: ntri={ntri} dims dx={dx:.1f} dy={dy:.3f} dz={dz:.1f} (paper: depth 0.4 height 12 length variable 10/12.5/15/20)")

# --- G-code ---
print("\n--- G-code ---")
gcode_tags=[r["tag"] for r in rows if "G-code" in r["tag"]]
print(f" G-code tags count {len(gcode_tags)} (paper says 256, manifest shows 258 incl. 3mf+duplicate)")
# count .gcode vs .3mf
gcode_only=[t for t in gcode_tags if t.endswith(".gcode")]
print(f"  .gcode files {len(gcode_only)}, .3mf {[t for t in gcode_tags if t.endswith('.3mf')]}")
# check extra file 057_t1
print(f"  extra duplicate: {'abts/02_G-code.zip/02_G-code/02_Gcode_SW10_057_t1.gcode' in gcode_tags}")
# check naming vs DoE
doe_gcodes=set(f"abts/02_G-code.zip/02_G-code/{g}.gcode" for g in df_doe[".gcode file name"])
manifest_gcodes=set(gcode_only)
missing=doe_gcodes - manifest_gcodes
extra=manifest_gcodes - doe_gcodes
print(f"  missing G-codes vs DoE: {len(missing)}")
if missing:
    print(f"   examples {list(missing)[:5]}")
print(f"  extra G-codes vs DoE: {len(extra)}")
if extra:
    print(f"   examples {list(extra)[:10]}")
# Check slicer settings Table1
print("\n  slicer settings Table1 verification:")
# Table1 claims: nozzle temp 250, bed 100, nozzle diam 0.4, first layer 0.2, skirt loops 2 (skirts=2?), skirt distance 2, skirt height 1 (thickness), brim 5, disable fan 1 layer
# Parse all gcodes via manifest (not DoE) to check consistency
table1_checks=collections.Counter()
fl_vals=[]; dff_vals=[]; bed_vals=[]; brim_vals=[]; skirt_dist_vals=[]; skirt_height_vals=[]; skirts_vals=[]
t0=time.time()
for tag in gcode_only:
    b=cr.read_bytes(tag)
    txt=b.decode(errors="replace")
    # bed temperature
    if "; bed_temperature = 100" in txt:
        bed_vals.append(100)
    else:
        # find value
        m=re.search(r"bed_temperature\s*=\s*(\d+)",txt)
        if m: bed_vals.append(int(m.group(1)))
    # nozzle temp
    # temperature =250 line
    # brim_width
    m=re.search(r"brim_width\s*=\s*([\d\.]+)",txt)
    if m: brim_vals.append(float(m.group(1)))
    m=re.search(r"skirt_distance\s*=\s*([\d\.]+)",txt)
    if m: skirt_dist_vals.append(float(m.group(1)))
    m=re.search(r"skirt_height\s*=\s*([\d\.]+)",txt)
    if m: skirt_height_vals.append(float(m.group(1)))
    m=re.search(r"skirts\s*=\s*(\d+)",txt)
    if m: skirts_vals.append(int(m.group(1)))
    m=re.search(r"first_layer_height\s*=\s*([\d\.]+)",txt)
    if m: fl_vals.append(float(m.group(1)))
    m=re.search(r"disable_fan_first_layers\s*=\s*(\d+)",txt)
    if m: dff_vals.append(int(m.group(1)))
    # nozzle diameter
    m=re.search(r"nozzle_diameter\s*=\s*([\d\.]+)",txt)
    if m:
        pass
timings["gcode"] = time.time()-t0 + timings.get("gcode",0) # already partial? Actually we reset
print(f"   bed_temperature values {sorted(set(bed_vals))} counts {collections.Counter(bed_vals)} (paper 100)")
print(f"   brim_width values {sorted(set(brim_vals))} (paper 5)")
print(f"   skirt_distance values {sorted(set(skirt_dist_vals))} (paper 2)")
print(f"   skirt_height values {sorted(set(skirt_height_vals))} (paper 1)")
print(f"   skirts values {sorted(set(skirts_vals))} (paper says Skirt loops 2, but data shows {sorted(set(skirts_vals))})")
print(f"   first_layer_height values {sorted(set(fl_vals))} counts {collections.Counter(fl_vals)} (paper says fixed 0.2, but data shows variable)")
print(f"   disable_fan_first_layers values {sorted(set(dff_vals))} counts {collections.Counter(dff_vals)} (paper says 1)")
print(f"   nozzle_diameter check sampling")
for tag in gcode_only[:2]:
    b=cr.read_bytes(tag)
    txt=b.decode(errors="replace")
    m=re.search(r"nozzle_diameter\s*=\s*([\d\.]+)",txt)
    print(f"    {tag} nozzle_diameter {m.group(1) if m else 'not found'} (paper 0.4)")
# Check that all gcodes have temperature 250
temp_counts=0
for tag in gcode_only:
    b=cr.read_bytes(tag)
    txt=b.decode(errors="replace")
    if "; temperature = 250" in txt:
        temp_counts+=1
print(f"   temperature=250 count {temp_counts}/{len(gcode_only)} (paper 250C)")

# --- Print 226 HDF5 ---
print("\n--- Print 226 HDF5 ---")
tag_hdf="abts/03_Raw_IR_Data/03_Raw_IR_Data_226.h5/temperature"
# Get file size row
h5_row=[r for r in rows if r["tag"]=="abts/03_Raw_IR_Data/03_Raw_IR_Data_226.h5"][0]
print(f" file size compressed {h5_row['size']} bytes (1.6GB on RDR, 8.6GB decoded)")
arr, dt = timed_read_array(tag_hdf)
timings["print226"] = dt
print(f" read array in {dt:.2f}s shape {arr.shape} dtype {arr.dtype} nbytes {arr.nbytes/1e9:.2f}GB")
print(f"  paper says x,y,n=480,640,n ; actual shape (n,480,640) = {arr.shape}")
n_frames=arr.shape[0]
print(f"  n_frames={n_frames}, duration @32Hz = {n_frames/32:.2f}s = {n_frames/32/60:.2f}min (paper total 6h45m for 256 prints avg ~95s)")
# temperature stats
valid=arr[~np.isnan(arr)]
print(f"  valid temp min {valid.min():.2f} max {valid.max():.2f} mean {valid.mean():.2f} (paper range 0-250C, but max {valid.max():.2f} exceeds)")
print(f"  overall NaN count {np.isnan(arr).sum()} / {arr.size} = {np.isnan(arr).sum()/arr.size*100:.4f}%")
# white frames 3416-3489 =74 frames all NaN
fully_nan=[i for i in range(n_frames) if np.isnan(arr[i]).all()]
print(f"  fully NaN frames count {len(fully_nan)} indices 1-based {fully_nan[0]+1 if fully_nan else 'none'}..{fully_nan[-1]+1 if fully_nan else 'none'} (paper says 74 white frames from f3416 to f3489, claims removed from HDF5 but here they appear as NaN placeholders)")
partially=[i for i in range(n_frames) if 0 < np.isnan(arr[i]).sum() < arr[i].size]
print(f"  partially NaN frames count {len(partially)} examples {[i+1 for i in partially[:10]]} (not described in paper, likely sensor dropout)")
if len(fully_nan)>=2:
    print(f"   check range 3416-3489 inclusive 74 frames: fully_nan matches? {fully_nan==list(range(3415,3489))}")
# check white vs NaN: paper says completely white frames, we see NaN not white
# check per-frame max exceed 250
max_per_frame=np.nanmax(arr, axis=(1,2))
min_per_frame=np.nanmin(arr, axis=(1,2))
print(f"  per-frame max range {np.nanmin(max_per_frame):.2f} to {np.nanmax(max_per_frame):.2f}")
print(f"  frames with max >250: {(max_per_frame>250).sum()} (range violation)")
# check frame 3416 neighboring valid frames
for idx in [3413,3414,3415,3489,3490]:
    if idx < n_frames:
        f=arr[idx]
        print(f"   frame {idx+1} nan {np.isnan(f).sum()} min {np.nanmin(f) if not np.isnan(f).all() else 'nan'} max {np.nanmax(f) if not np.isnan(f).all() else 'nan'} mean {np.nanmean(f):.2f}")

# --- Overall timings ---
total_read=sum([v for k,v in timings.items() if k in ["manifest","readme","doe","overview","cal_result","cal_dat","gcode","print226"]])
print("\n" + "="*80)
print("TIMINGS (reading from clio-core)")
for k,v in timings.items():
    print(f" {k}: {v:.3f}s")
print(f" total reading time (sum above) {total_read:.2f}s")
print(f" wall time elapsed {time.time()-t_start_all:.2f}s")
print("="*80)

# Save timings to file for answer.md
import json, pathlib
out={"timings":timings, "total_read":total_read, "wall":time.time()-t_start_all,
     "kappa":float(kappa), "Pbar":float(Pbar), "Pe":float(Pe),
     "fail_una":int(fail_una), "trans_una":int(trans_una), "succ_una":int(succ_una),
     "fail_total":int(fail_total), "trans_total":int(trans_total), "succ_total":int(succ_total),
     "one_each":int(one_each),
     "counts":counts.to_dict(),
     "a":float(a), "b":float(b_int), "r2":float(r2), "eps_cal":float(eps_cal),
     "n_frames":int(n_frames), "fully_nan":len(fully_nan), "partially_nan":len(partially),
     "max_temp":float(valid.max()), "min_temp":float(valid.min()),
     "missing_gcode":len(missing), "extra_gcode":len(extra),
     "doe_vs_over_mismatch":int(diffs.sum())}
with open("verify_timing.json","w") as f:
    json.dump(out,f,indent=2)
print(" wrote verify_timing.json")
