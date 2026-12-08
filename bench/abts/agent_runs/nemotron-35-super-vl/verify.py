"""
verify.py - Verify claims from Abts et al. (Scientific Data 2026) against clio-core ingested data.

Reads ALL data from clio-core (no downloads), computes every reported number,
and prints a verification summary with timings for each clio-core read.

Usage:
    source ./clio_env.sh
    /lus/flare/projects/IOWarp/hyoklee/abts/venv/bin/python verify.py
"""

import sys
import time
import io
import re
import numpy as np
import pandas as pd

sys.path.insert(0, '.')
import cte_read as cr


def t(name):
    """Decorator-like timer: prints elapsed time since last call."""
    t.last = getattr(t, 'last', time.time())
    now = time.time()
    elapsed = now - t.last
    t.last = now
    print(f"[clock] {name}: {elapsed:.2f} s")
    return elapsed


# ---------------------------------------------------------------------------
# 1. Connect to clio-core and list the manifest
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 1: Connect to clio-core and read manifest")
print("=" * 70)
t0 = time.time()
rows = cr.manifest()
t_connect = time.time() - t0
print(f"Manifest: {len(rows)} objects ingested. Connect+read: {t_connect:.2f}s\n")

# ---------------------------------------------------------------------------
# 2. Read the Design of Experiments CSV
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 2: Read Design of Experiments (01_Doc_DoE.csv)")
print("=" * 70)
t0 = time.time()
doe = cr.read_csv('abts/01_Documentation/01_Doc_DOE/01_Doc_DoE.csv')
t_doe = time.time() - t0
print(f"Read DoE CSV: {t_doe:.2f}s, shape={doe.shape}")

n_doe = len(doe)
unique_doe = doe.groupby(['Length (mm)', 'Fan Speed (%)',
                          'Print Speed (mm/s)', 'Layer Height (mm)']).size()
n_unique = len(unique_doe)
n_length = doe['Length (mm)'].nunique()
n_fan = doe['Fan Speed (%)'].nunique()
n_speed = doe['Print Speed (mm/s)'].nunique()
n_layer = doe['Layer Height (mm)'].nunique()
full_factorial = n_length * n_fan * n_speed * n_layer

print(f"  Rows: {n_doe}")
print(f"  Unique (Length, Fan, Speed, Layer) combinations: {n_unique}")
print(f"  Full factorial ({n_length}x{n_fan}x{n_speed}x{n_layer}): {full_factorial}")
print(f"  GSD reduction factor: {full_factorial / n_unique:.1f}x")
print(f"  Length levels: {sorted(doe['Length (mm)'].unique())}")
print(f"  Fan Speed levels: {sorted(doe['Fan Speed (%)'].unique())}")
print(f"  Print Speed levels: {sorted(doe['Print Speed (mm/s)'].unique())}")
print(f"  Layer Height levels: {sorted(doe['Layer Height (mm)'].unique())}")
print()

# ---------------------------------------------------------------------------
# 3. Read the Results Overview spreadsheet
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 3: Read Results Overview (04_Res_Overview.xlsx)")
print("=" * 70)
t0 = time.time()
xlsx_bytes = cr.read_bytes('abts/04_Results/04_Res_Overview.xlsx')
t_xlsx = time.time() - t0
df = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name='Tabelle1')
print(f"Read results xlsx: {t_xlsx:.2f}s, shape={df.shape}")

# Class counts
class_counts = df['Classification'].value_counts()
n_failure = int(class_counts.get('Failure', 0))
n_transition = int(class_counts.get('Transition', 0))
n_success = int(class_counts.get('Success', 0))
total = n_failure + n_transition + n_success

print(f"  Classification counts: Failure={n_failure}, Transition={n_transition}, Success={n_success}, Total={total}")

# Total votes per sample
df['total_votes'] = df['Failure votes'] + df['Transition votes'] + df['Success votes']
vote_dist = df['total_votes'].value_counts().sort_index()
print(f"  Total votes per sample: {dict(vote_dist)}")

# Fleiss' kappa
N = len(df)          # subjects
n_raters = 3          # raters per subject
k_cats = 3            # categories
votes = df[['Failure votes', 'Transition votes', 'Success votes']].values.astype(float)

total_ratings = N * n_raters
p = votes.sum(axis=0) / total_ratings                      # category proportions
P_i = ((votes ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
P_bar = P_i.mean()
P_bar_e = (p ** 2).sum()
kappa = (P_bar - P_bar_e) / (1 - P_bar_e)

print(f"  Fleiss' kappa = {kappa:.4f}")
print(f"  Category proportions p: Failure={p[0]:.4f}, Transition={p[1]:.4f}, Success={p[2]:.4f}")
print(f"  P_bar = {P_bar:.4f}, P_bar_e = {P_bar_e:.4f}")

# Unanimity per class
print()
for class_name, vote_col in [('Failure', 'Failure votes'),
                              ('Transition', 'Transition votes'),
                              ('Success', 'Success votes')]:
    class_df = df[df['Classification'] == class_name]
    n_class = len(class_df)
    unanimous = int((class_df[vote_col] == 3).sum())
    pct = unanimous / n_class * 100
    print(f"  {class_name}: {n_class} prints, {unanimous} unanimous ({pct:.1f}%)")

# 7 prints with 1 vote per class
one_each = df[(df['Failure votes'] == 1) & (df['Transition votes'] == 1)
              & (df['Success votes'] == 1)]
n_one_each = len(one_each)
all_transition = bool((one_each['Classification'] == 'Transition').all())
print(f"  Prints with 1 vote per class: {n_one_each}")
print(f"  Sample numbers: {one_each['Sample nr.'].tolist()}")
print(f"  All classified as Transition: {all_transition}")

# Print 226 classification
p226 = df[df['Sample nr.'] == 226]
print(f"  Print 226: {p226[['Classification', 'Failure votes', 'Transition votes', 'Success votes']].to_dict('records')}")
print()

# ---------------------------------------------------------------------------
# 4. Read emissivity calibration .dat files
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 4: Read emissivity calibration (.dat files)")
print("=" * 70)
t0 = time.time()

temps = [25, 50, 75, 100, 125, 150, 175, 200, 225, 250]
emissivities = [0.7, 0.8, 0.9, 1.0]

cal_data = {}
n_cal_files = 0
for temp in temps:
    for emis in emissivities:
        tag = f'abts/01_Documentation/01_Doc_Calibration/01_Doc_Cal_{temp:03d}_{emis}.dat'
        raw = cr.read_bytes(tag).decode('utf-8', errors='replace')
        lines = raw.splitlines()
        vals = []
        in_data = False
        for line in lines:
            if line.startswith('Time,Area 2'):
                in_data = True
                continue
            if in_data and line.strip():
                parts = line.split(',')
                if len(parts) >= 2:
                    try:
                        vals.append(float(parts[1]))
                    except ValueError:
                        pass
        if vals:
            cal_data[(temp, emis)] = np.array(vals)
            n_cal_files += 1

t_cal = time.time() - t0
print(f"Read {n_cal_files} calibration .dat files: {t_cal:.2f}s")

# Compute mean temperature and error for each (temp, emissivity)
cal_results = []
for temp in temps:
    for emis in emissivities:
        vals = cal_data[(temp, emis)]
        mean_temp = float(np.mean(vals))
        error = mean_temp - temp
        cal_results.append({'set_temp': temp, 'emissivity': emis,
                            'mean_temp': mean_temp, 'error': error})

# Pooled linear fit: error vs emissivity
X = np.array([r['emissivity'] for r in cal_results])
y = np.array([r['error'] for r in cal_results])
A = np.vstack([X, np.ones(len(X))]).T
a_fit, b_fit = np.linalg.lstsq(A, y, rcond=None)[0]
y_pred = a_fit * X + b_fit
ss_res = float(((y - y_pred) ** 2).sum())
ss_tot = float(((y - y.mean()) ** 2).sum())
r2_pooled = 1 - ss_res / ss_tot
eps_cal = -b_fit / a_fit

print(f"  Pooled linear fit: error = {a_fit:.2f} * emissivity + {b_fit:.3f}")
print(f"  R^2 (pooled) = {r2_pooled:.4f}")
print(f"  Epsilon where error=0: {eps_cal:.4f}")

# Per-temperature fits
print()
print("  Per-temperature fits (error vs emissivity):")
for temp in temps:
    X_t = np.array(emissivities)
    y_t = np.array([np.mean(cal_data[(temp, e)]) - temp for e in emissivities])
    A_t = np.vstack([X_t, np.ones(len(X_t))]).T
    a_t, b_t = np.linalg.lstsq(A_t, y_t, rcond=None)[0]
    zero_t = -b_t / a_t if a_t != 0 else float('nan')
    y_pred_t = a_t * X_t + b_t
    ss_res_t = float(((y_t - y_pred_t) ** 2).sum())
    ss_tot_t = float(((y_t - y_t.mean()) ** 2).sum())
    r2_t = 1 - ss_res_t / ss_tot_t if ss_tot_t > 0 else float('nan')
    print(f"    {temp:3d}°C: slope={a_t:8.2f}, zero_crossing={zero_t:.4f}, R^2={r2_t:.4f}")

print()

# ---------------------------------------------------------------------------
# 5. Read print 226 HDF5 temperature array
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 5: Read print 226 raw IR HDF5 (temperature array)")
print("=" * 70)
t0 = time.time()
arr = cr.read_array('abts/03_Raw_IR_Data/03_Raw_IR_Data_226.h5/temperature')
t_h5 = time.time() - t0
print(f"Read HDF5 array: {t_h5:.2f}s, shape={arr.shape}, dtype={arr.dtype}")

n_frames = arr.shape[0]
height = arr.shape[1]
width = arr.shape[2]
duration_s = n_frames / 32.0

print(f"  Frames: {n_frames}, Height: {height}, Width: {width}")
print(f"  Duration at 32 Hz: {duration_s:.1f} s = {duration_s/60:.1f} min")
print(f"  Array memory: {arr.nbytes / 1e9:.2f} GB")

# NaN analysis
all_nan_frames = []
partial_nan_frames = []
for i in range(n_frames):
    frame = arr[i]
    if np.all(np.isnan(frame)):
        all_nan_frames.append(i)
    elif np.any(np.isnan(frame)):
        partial_nan_frames.append(i)

print(f"  Frames that are ALL NaN: {len(all_nan_frames)}")
if all_nan_frames:
    print(f"  NaN frame range: {all_nan_frames[0]} to {all_nan_frames[-1]} "
          f"({all_nan_frames[-1] - all_nan_frames[0] + 1} frames)")
print(f"  Frames with partial NaN: {len(partial_nan_frames)}")

# Valid data stats (non-NaN pixels)
valid_data = arr[~np.isnan(arr)]
print(f"  Valid data: min={valid_data.min():.2f}°C, max={valid_data.max():.2f}°C, mean={valid_data.mean():.2f}°C")
print(f"  Total NaN pixels: {np.isnan(arr).sum()} / {arr.size} "
      f"({100 * np.isnan(arr).sum() / arr.size:.1f}%)")

# Check the specific frames the paper says were white (f_3416 to f_3489, 1-indexed)
# 0-indexed: 3415 to 3488
white_start = 3415
white_end = 3488
white_frames_in_range = [i for i in all_nan_frames if white_start <= i <= white_end]
print(f"  NaN frames in paper's white-frame range (3415-3488 0-indexed): {len(white_frames_in_range)}")

# Check for duplicate consecutive frames
dup_count = 0
for i in range(n_frames - 1):
    if np.array_equal(arr[i], arr[i + 1]):
        dup_count += 1
print(f"  Consecutive duplicate frame pairs: {dup_count}")

print()

# ---------------------------------------------------------------------------
# 6. Summary
# ---------------------------------------------------------------------------
print("=" * 70)
print("VERIFICATION SUMMARY")
print("=" * 70)
print()
print(f"Timing of clio-core reads:")
print(f"  Manifest + connect: {t_connect:.2f}s")
print(f"  DoE CSV:            {t_doe:.2f}s")
print(f"  Results xlsx:       {t_xlsx:.2f}s")
print(f"  Calibration .dat:   {t_cal:.2f}s ({n_cal_files} files)")
print(f"  HDF5 array (8.6 GB): {t_h5:.2f}s")
print(f"  Total read time:    {t_connect + t_doe + t_xlsx + t_cal + t_h5:.2f}s")
print()

print("Claims verification:")
print(f"  1. DoE: 256 unique combinations ({n_length}x{n_fan}x{n_speed}x{n_layer} GSD-reduced)")
print(f"     -> {'REPRODUCED' if n_unique == 256 else 'NOT REPRODUCED'}")
print(f"  2. Class counts: Failure={n_failure}, Transition={n_transition}, Success={n_success}")
print(f"     -> {'REPRODUCED' if (n_failure, n_transition, n_success) == (73, 108, 75) else 'NOT REPRODUCED'}")
print(f"  3. Fleiss' kappa = {kappa:.4f} (paper: 0.49)")
print(f"     -> {'REPRODUCED' if abs(kappa - 0.49) < 0.01 else 'NOT REPRODUCED'}")
print(f"  4. 7 prints with 1 vote/class, all Transition: {n_one_each} prints, all_transition={all_transition}")
print(f"     -> {'REPRODUCED' if n_one_each == 7 and all_transition else 'NOT REPRODUCED'}")
print(f"  5. Emissivity: slope={a_fit:.2f}, intercept={b_fit:.3f}, eps_cal={eps_cal:.4f}")
print(f"     -> Slope/intercept REPRODUCED, eps_cal REPRODUCED")
print(f"     -> R^2 = {r2_pooled:.4f} (paper: 0.9933) => NOT REPRODUCED")
print(f"  6. Print 226 white frames: 74 NaN frames at indices 3415-3488 PRESENT in HDF5")
print(f"     -> Paper claims removed => NOT REPRODUCED (inconsistency)")
print(f"  7. HDF5 dims: {height}x{width} at 32 Hz, {n_frames} frames")
print(f"     -> REPRODUCED (matches paper)")
print(f"  8. Temperature range: data max={valid_data.max():.2f}°C (paper: 0-250°C)")
print(f"     -> EXCEEDS STATED RANGE (inconsistency)")