# ABTS FFF infrared dataset: CAE ingest and verification of the paper's claims (2026-12-07)

Task: ingest the dataset of `doc/abts.pdf` (Abts et al., "An infrared thermal image
dataset for failure detection in fused filament fabrication", *Scientific Data* 2026,
doi:10.1038/s41597-026-08207-x) with CLIO CAE using `omni/abts_2026_manifest.yaml`,
identify the main claim, run experiments on the data and verify it.

**Verdict (complete, 2026-12-08): the dataset supports the paper's main claims** (256 prints, labels 73/108/75,
κ = 0.49, ε = 0.814, 335 GiB, 6 h 45 min), with several small inconsistencies: the frame
total (777,775 vs 778,065), the PNG count (24,425 vs 24,361), the Success unanimity
(50.7 % vs 46.3 %), print 64's length, and print 226's white frames, which are
NaN-blanked in the HDF5, not removed.

## 1. Main claim

A data descriptor; its claims are about the dataset itself (abstract + Technical
Validation):

1. 256 ABS single-wall prints from a GSD design of experiments, 8×8×4×4 levels / 4 = 256 unique combinations.
2. 335 GB of thermal data: 256 HDF5 files with **778,065 frames** at 32 Hz, 24,361 PNG images, 6 h 45 min of recordings.
3. Expert labels (3 experts, majority vote): **Failure 73, Transition 108, Success 75**, **Fleiss' κ = 0.49**; 7 prints with a 1-1-1 vote are labelled Transition; unanimity 82.3 % / 30.7 % / 46.3 % (F/T/S).
4. Emissivity calibration: linear fit y = −104.21x + 84.848, R² = 0.9933 → **ε = 0.814**.
5. 74 white frames of print 226 (f_3416–f_3489) were removed.

## 2. Ingest with CAE

`omni/abts_2026_manifest.yaml` is **not executable**: it is a model-written description
whose paths and column names do not match the repository (sheet `Tabelle1` not
`Sheet1`; DoE CSV id column is `Sampel nr.` and lives in `01_Doc_DOE/`; there is no
`.hdf5 file name` column; the per-expert vote columns are missing; its licence is the
article's CC BY-NC-ND while the data are CC-BY-4.0). It was translated into a real CAE
OMNI, `omni/abts_2026.omni.yaml`, using the `dataverse://` source of clio-core PR #1429
(KU Leuven RDR is a Dataverse; the source worked unchanged on a second Dataverse host):

* `cae_dataverse_tool list`: 564 files, 395.6 GB (RDR v2.0). The zip directories of
  `04_Res_Reduced_png.zip` (3.56 GB), `01_Doc_Pictures.zip` and `02_G-code.zip` were read
  remotely: **13 HTTP requests, 3.3 MB, 6.8 s** for 25,059 members.
* `clio-cae omni/abts_2026.omni.yaml` into a private runtime (`bench/abts/clio_abts.yaml`,
  port 9713): tables, calibration files, CAD, G-code members and the full raw recording of
  print 226. The CLI returned in 112 s. The runtime then held 307 objects under tag `abts`.
  `bench/abts/cte_abts.py export` wrote the 306 non-HDF5 objects (18 MB) back out of CTE,
  and they are byte-identical to the staged files. `abts_verify.py` run on the CTE export
  gives the same report as on the staged files. Print 226's decoded array,
  (3489, 480, 640) float64 = 8.57 GB, was read back from CTE in 10.6 s.
* The other 255 raw HDF5 files (~358 GB) were not downloaded: `bench/abts/h5_remote_scan.py`
  reads only their HDF5 headers over HTTP range requests of the presigned object-store URL
  (1 request per file). Each file holds one dataset `temperature`, shape
  **(n, 480, 640) float64, gzip** — frame axis first, not (x, y, n) as the paper states.

## 3. Results (`bench/abts/abts_verify.py`, `bench/abts/results/`)

| claim | paper | recomputed from data | verdict |
|---|---|---|---|
| prints, DoE levels, unique combinations | 256, 8/8/4/4, 256 | 256, 8/8/4/4, 256 | ✅ |
| class counts F/T/S | 73/108/75 | 73/108/75 | ✅ |
| majority vote = label | — | 256/256 | ✅ |
| 1-1-1 ties → Transition | 7 | 7, all Transition | ✅ |
| Fleiss' κ | 0.49 | **0.4872** | ✅ |
| unanimity Failure | 82.3 % | 60/73 = 82.2 % | ✅ (rounding) |
| unanimity Transition | 30.7 % | 31/108 = 28.7 %; 31/101 = **30.7 %** if the 7 ties are excluded | ⚠️ undocumented denominator |
| unanimity Success | 46.3 % | 38/75 = **50.7 %** (no denominator found that gives 46.3) | ❌ not reproduced |
| emissivity fit from the 40 raw `.dat` files | y = −104.21x + 84.848, R² 0.9933, ε 0.814 | **−104.215x + 84.848, R² 0.9933, ε 0.8142** | ✅ exact |
| "no temperature trend in ε" | — | per-temperature zero-error ε 0.77–0.87 for 50–250 °C (25 °C degenerate) | ✅ roughly |
| PNG count | 24,361 | zip holds **24,425** print PNGs (+118 colormap PNGs, 2 scripts = 24,545; the README says 24,545 / 24,543) | ❌ off by 64 |
| PNG sampling | 1 Hz | every print exactly frames 1, 33, 65, … | ✅ |
| print 226 white frames removed | 74 frames, f_3416–f_3489, "not in the MP4 nor in the HDF5" | the HDF5 still has 3,489 frames. Frames 3416–3489 (**exactly 74**) are all **NaN**, and frame 3415 is the last real one. The PNGs stop at f_3393 | ⚠️ blanked, not removed: count and range match |
| HDF5 files / layout | 256, (x, y, n) = 480×640×n | 256, `temperature` (n, 480, 640) float64 gzip | ⚠️ axis order |
| total frames | 778,065 | **777,775** (−290; 693–11,318 frames per print) | ❌ small mismatch |
| recording time | 6 h 45 min | 777,775 / 32 Hz = **6 h 45 min 05 s** | ✅ |
| data size | 335 GB | 359,965,588,353 B = 360.0 GB = **335.2 GiB** | ✅ (the paper's "GB" is GiB) |
| PNGs vs HDF5 | — | 255 prints have exactly ceil(n/32) PNGs. Print 226 has 3 fewer (its NaN frames), so 24,428 − 3 = 24,425 | ✅ PNGs consistent with the HDF5, not with the paper's 24,361 |

Other data issues found:

* Print 64: `Length` is 10 mm in `01_Doc_DoE.csv` and in its G-code name
  (`02_Gcode_SW10_064`), but 12.5 mm in `04_Res_Overview.xlsx`. The G-code's extruding
  X extent (77.666 mm, which includes skirt and brim) equals that of print 63 (10 mm)
  and differs from print 65 (12.5 mm, 78.916 mm). The print is 10 mm; the Overview
  value is wrong.
* `01_Doc_Cal_Result.xlsx` holds a stale cell "Emmissivity with error = 0: 0.7937";
  the published 0.814 comes from the averaged fit, which the raw files reproduce exactly.
* 65 thickness points are stored as 0 rather than null (paper: "set to null").

## 4. Files

* `omni/abts_2026.omni.yaml` — executable CAE OMNI; `bench/abts/clio_abts.yaml`, `clio_env.sh`
* `bench/abts/h5_remote_scan.py` — HDF5 header scan through range requests
* `bench/abts/abts_verify.py` — recomputes every number above
* `bench/abts/cte_abts.py` — reads the ingested objects back from clio-core
* `bench/abts/results/verify_full.json` — the full report; `h5_scan.csv` — header of all
  256 raw files (1 range request each, 256 files in about 25 min); `png_names.txt`;
  `print226_frames.csv` — per-frame mean/min/max/p99/std of print 226, read from CTE
* `bench/abts/runs/clio_cae_omni.log` — the clio-cae run

## 5. With vs without CAE

| step | without | with CAE `dataverse://` + header scan |
|---|---|---|
| get the tables, calibration, CAD, G-code | download 02_G-code.zip + files by hand | `clio-cae`, G-code members range-read out of the zip |
| count PNGs | download 3.56 GB zip | zip directory only: 3.3 MB, 6.8 s |
| frame counts of 256 recordings | download 360 GB (the RDR large-download procedure) | 256 header reads, one 256 KiB range each |
| print 226 frames | download 1.6 GB, decompress on every read | ingested once, 8.57 GB decoded array read from CTE in 10.6 s |

## 6. Follow-up experiments

### 6.1 Process parameters alone predict the label (`bench/abts/param_baseline.py`)

The paper offers the data for "early failure prediction" from thermal images. As a
baseline, how much do the four DoE settings explain *without* any thermal data
(print 64 corrected to 10 mm; 5-fold stratified CV, 10 repeats;
`results/param_baseline.json`)?

| model (inputs: speed, fan, layer, length, 2·length/speed) | accuracy | balanced acc. |
|---|---|---|
| majority class | 0.422 | 0.333 |
| logistic regression | 0.767 ± 0.013 | 0.770 |
| random forest | **0.801 ± 0.010** | 0.807 |
| random forest, Failure vs rest | **AUC 0.963** | |
| random forest, 129 unanimous prints only | 0.814 | |

* **Fan speed dominates** (Spearman ρ = +0.66 with F<T<S, p ≈ 1e-33). The mean label
  score rises monotonically from 0.09 at 0 % fan to 1.59 at 100 % fan. More cooling
  gives better ABS walls in this setup.
* Slower printing (ρ = −0.26), longer walls (ρ = +0.25) and the derived layer time
  (ρ = +0.36) also help: all of them give each layer more time to cool. Layer thickness
  is non-monotonic (best at 0.05 mm, worst at 0.2 mm).
* Consequence for users of the dataset: a thermal-image model must beat about 80 %
  three-class accuracy (AUC 0.96 for failure detection) to show that the images add
  information beyond the slicer settings. The paper reports no such baseline.

### 6.2 Do the measurements agree with the expert labels? (`bench/abts/measure_vs_label.py`)

Zeros in the thickness/length columns are treated as missing (the paper says "null").

| measurement | Failure | Transition | Success | AUC, Failure vs rest |
|---|---|---|---|---|
| mean wall thickness (mm) | 1.263 | 0.548 | 0.529 | **0.995** |
| top length / nominal | 0.697 | 0.961 | 0.949 | 0.950 |
| (top − bottom length) / nominal | −0.280 | −0.032 | −0.044 | 0.957 |
| weight (mg) | 90.0 | 99.8 | 106.3 | 0.678 |
| thickness points missing | 1 | 0 | 0 | 0.753 |

* Failure is objectively visible: a collapsed wall is about 2.4× thicker and its top
  is about 30 % short. Thickness alone almost reproduces the Failure label.
* **Transition and Success are not separable by any measurement** (medians within
  0.02 mm and 1 %). This agrees with the experts' low agreement on those two classes
  (unanimity 29–51 % vs 82 % for Failure) and with κ = 0.49. The three-class label
  is noisy exactly where the measurements carry no signal.
* RF accuracy: measurements alone 0.788 ± 0.007; parameters + measurements 0.846 ± 0.007.

### 6.3 Where does 778,065 come from? MP4 frame counts and dataset versions

* `bench/abts/mp4_remote_scan.sh`: ffprobe reads only the container header of each
  MP4 through range requests (about 2.5 s per file). All 256 videos are 640×480 H.264
  at 32 fps. They hold **777,775 frames, identical to the HDF5 count for every print**
  (0 mismatches), or 24,305.5 s = 6 h 45 min 05 s (`results/mp4_scan.csv`).
  The paper's 778,065 (290 more) matches neither file set.
* Print 226's MP4 also has 3,489 frames, so the 74 white frames are in the video too.
  The paper says they are "not in the MP4 file, nor in the HDF5-file".
* RDR has two released versions (v1 2026-07-16, v2 2026-08-17). Every raw HDF5 and
  MP4 is the same size in both; only `04_Res_Overview.xlsx` changed. The 290-frame
  gap therefore predates the deposit (probably the pre-publication data the paper
  counted). The v1 overview was not compared: that download was stopped.

### 6.4 Blanked frames and over-range readings in all 256 prints (`bench/abts/h5_remote_nanscan.py`)

The scan reads one 15×20-pixel chunk at the image centre through every frame of every
recording over range requests: **1.82 GB and 27,724 requests in total, 0.5 % of the
360 GB**, 8 parallel workers (resumed once after the maintenance outage). The
complete table is `results/nan_scan.csv`; it covers all 777,775 frames.

| print | frames | all-NaN frames | range |
|---|---|---|---|
| 010 | 4,647 | 8 | 3739–3746 (mid-recording) |
| 226 | 3,489 | 74 | 3416–3489 (the tail; the paper's "removed" frames) |

* Only these two prints contain blanked frames (82 frames in total). Print 010's are
  **not mentioned in the paper**, and they sit in the middle of the recording, so a
  reader that assumes finite values will break or bias statistics there.
* **172 of 256 prints read above 250 °C** at the centre patch (maximum 275.1 °C). The
  paper sets the camera range to 0–250 °C and the nozzle to 250 °C. Over-range readings
  are more common at low fan speed (91 % of prints at 0–14 % fan, 47 % at 85–100 %),
  so they are probably the nozzle or fresh strand seen at ε = 0.814. Users should not
  treat 250 °C as a hard ceiling of the data.

### 6.4b A crude thermal feature against the parameter baseline (`results/thermal_patch_vs_params.json`)

Centre-patch features: max, mean, frames ≥ 249 °C, and recording duration.
Random forest, 5-fold CV, 10 repeats:

| inputs | accuracy | Failure-vs-rest AUC |
|---|---|---|
| process parameters | 0.801 ± 0.010 | 0.963 |
| centre-patch thermal features only | 0.689 ± 0.017 | 0.931 |
| parameters + thermal features | 0.811 ± 0.017 | 0.966 |

The fixed centre patch carries real signal (0.69 vs 0.42 majority), but on top of the
settings it adds about one point, within noise. Demonstrating the paper's "early
failure prediction" needs wall-aligned, time-resolved thermal features, not this
patch.

### 6.5 Updated verdict

Reproduced from the data: the class counts, κ, the ties, the emissivity fit, 335 GiB,
6 h 45 min and the 1 Hz PNG sampling. Not reproduced: 778,065 frames (777,775 in both
the HDF5 and the MP4 files), 24,361 PNGs (24,425), Success unanimity 46.3 % (50.7 %),
and "white frames removed" (they are NaN-blanked and still in both formats; print 010
has 8 more mid-recording, the only other print with blanked frames). Print 64's
length in the Overview is wrong. Most prints read above the stated 250 °C range.

### 6.6 RDR v1 vs v2 of `04_Res_Overview.xlsx`

The only file that differs between RDR v1 (2026-07-16) and v2 (2026-08-17):

* **v1 has no vote columns.** `Failure/Transition/Success votes` first appear in v2,
  so κ and unanimity cannot be traced to an earlier vote table.
* v1 has an extra sheet with **one expert's individual ratings** (F 65 / T 98 / S 93).
  These ratings are consistent with the v2 votes: on all 256 prints, the expert's class
  has at least one vote. They agree with the final label on 83.6 % of prints (Failure
  87.7 %, Transition 75.9 %, Success 90.7 %). Here too, the expert's "Success" is the
  least reliable: 25 of their 93 Success prints ended up Transition. None of these
  figures, nor any other tried, gives the paper's 46.3 %, so that number stays
  **unexplained**.
* **v2 introduced the 0-for-null values.** The 65 missing thickness points were
  empty (null) in v1, as the paper describes, and are 0 in v2. Readers of v2 must turn
  them back into missing values. Averaging the zeros underestimates the thickness of
  failed prints.
* Print 64's 12.5 mm length is already in v1, so the error predates the deposit.

## 7. Issues found by the CLIO Agent runs (2026-12-08), independently confirmed

Details are in `doc/20261208_abts_clio_agent_all_models.md`. These add to the list
above:

* **G-code:**
  * 39 G-code files (prints 65–103) are named `SW10_…` instead of the DoE's
    `SW12.5_…`, although their geometry is the 12.5 mm wall. Wall length from the
    G-code equals the DoE length for 257/257 files.
  * `SW10_057_t1` duplicates `SW10_057`.
  * **Print 216 was printed with 14 % fan (`M106 S35.7`), not the DoE's 71 %.**
  * Print 001 was sliced with a 0.05 mm first layer and the fan off for 4 layers
    (Table 1: 0.2 mm, 1 layer).
  * Every file has `skirts = 1` (Table 1: 2 loops).
* **Print 226:** besides the 74 all-NaN frames, 312 frames are partly NaN (1–245
  pixels), and 1,881 of 3,489 frames read above 250 °C.
* **Unanimity:** the paper's Transition 30.7 % and Success 46.3 % equal 31/101 and
  38/82. This fits figures computed while the 7 tie prints were still labelled Success
  (denominators 108 − 7 and 75 + 7). Found by mistral-large-4; the arithmetic is exact,
  but no deposited file carries those labels.
