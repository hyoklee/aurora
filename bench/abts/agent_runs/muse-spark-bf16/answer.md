# Verification of Abts et al. 2026 — claims vs ingested clio-core data

*Data source: `clio-core` runtime via `abts_omni.yaml` — README, DoE CSV, `04_Res_Overview.xlsx`, 40 emissivity `.dat` + `01_Doc_Cal_Result.xlsx`, 4 CAD STL, 257 G-code + 1 3MF, and print 226 HDF5 `temperature` dataset. All numbers below were recomputed by [`verify.py`](workspace-file:/lus/flare/projects/IOWarp/hyoklee/abts_agent/agent097_muse-spark-bf16/verify.py) reading only from clio-core. Timings are in §3.*

## 1. Claims table

| # | Paper statement (with §) | Computed from ingested data | Verdict |
|---|---|---|---|
| 1 | **256 FFF prints** total (Abstract, Methods). | `manifest` = 307 objects; `01_Doc_DoE.csv` = 256 rows, `04_Res_Overview.xlsx` `Tabelle1` = 256 rows (`A1:Q257`). Unique `Sampel nr.` 1–256, unique `.gcode file name` 256, unique `.png file name` 256. | **reproduced** |
| 2 | **DoE variables & levels** Table 2: Print Speed 8 levels `20/37/54/71/88/105/122/140`, Fan Speed 8 levels `0/14/28/42/57/71/85/100`, Layer Height 4 levels `0.05/0.1/0.2/0.3`, Length 4 levels `10/12.5/15/20` (Methods, p.3). | Exactly those sets in CSV; balanced: each Length 64, each Layer Height 64, each Speed 32, each Fan 32. `.stl`↔ Length mapping consistent. | **reproduced** |
| 3 | **GSD reduction factor 4:** `8·8·4·4 /4 =256` unique combos (p.4). | Full factorial 1024; ingested 256 rows, 256 unique combos, no duplicates. | **reproduced** |
| 4 | **Material ABS** λ=0.14–0.20 W/m·K, **ε=0.814** from calibration (Methods, Technical validation). | λ not in ingested tables → **not checkable**. ε recomputed from 40 `.dat` files: mean error per ε = 12.80, −0.12, −8.46, −19.16 ; linear fit `y=−104.215·x+84.848`, `R²=0.9933`, root `ε_cal=0.8142` vs paper `y=−104.21x+84.848, R²=0.9933, ε=0.814`. | **reproduced** (ε) / **not checkable** (λ) |
| 5 | **Equipment:** Prusa i3 MK3, Optris PI640 640×480, 7.5–13 µm, 75 mK, ±2 °C/±2%, **0–250 °C @32 Hz**, 10 cm, air guide removed (Methods). | Resolution reproduced: HDF5 shape `(3489,480,640)` = 640×480 per frame. Frame rate 32 Hz used for duration calc (109.0 s for print 226, avg ~95 s → 6h45m plausible). Accuracy / spectral range not in ingested data. Thermal range **not reproduced** (see #22). | **reproduced** (resolution/rate) / **not checkable** (other specs) / **not reproduced** (range) |
| 6 | **Geometry:** single wall **depth 0.4 mm, height 12 mm**, variable **length 10–20 mm**, 4 STL files (Methods, p.3). | Binary STL parsed: 12 triangles each, extents `dx` 10.0/12.5/15.0/20.0, `dy` 0.400, `dz` 12.0. | **reproduced** |
| 7a | **Slicer Table 1:** Nozzle 250 °C, Bed 100 °C, Nozzle Ø 0.4 mm, Brim 5 mm, Skirt distance 2 mm, Skirt thickness 1 layer, (p.3). | All 257 G-codes: `; temperature =250` 257/257, `; bed_temperature =100` 257/257, `; nozzle_diameter =0.4` (sampled), `; brim_width =5.0`, `; skirt_distance =2.0`, `; skirt_height =1.0` — all match. | **reproduced** |
| 7b | Table 1: **First layer thickness 0.2 mm** fixed. | G-code `first_layer_height` = 0.2 for 256 files but **0.05 for 1 file** (`SW10_001`). Paper says fixed. | **not reproduced** |
| 7c | Table 1: **Skirt loops 2**, **Disable fan for first 1 layer**. | G-code `skirts =1` for all 257 (not 2); `disable_fan_first_layers =1` for 256 but **=4 for 1 file** (`SW10_001`). | **not reproduced** |
| 8 | **Evaluation:** 3 experts, 3 categories (Success/Transition/Failure), majority vote (Methods p.4). | `Tabelle1` has `Failure votes`+`Transition votes`+`Success votes` =3 for every row, no other pattern. | **reproduced** |
| 9 | **Dataset size:** 335 GB, 256 HDF5, **778 065 frames**, 24 361 PNG, **6 h 45 min** (Abstract, Data Record). | Only print 226 HDF5 ingested; total not in manifest (other 255 HDF5 only as remote headers, PNG/MP4 not ingested). | **not checkable from the ingested data** |
| 10 | **Class counts:** Failure 73, Transition 108, Success 75 (Technical validation p.6). | `Classification` value_counts exactly 73/108/75. | **reproduced** |
| 11 | **7 prints have 1 vote per class**, classified as Transition (p.6). | `1-1-1` rows =7 (samples 8,32,41,42,114,140,190), all `Transition`. | **reproduced** |
| 12 | **Fleiss' κ =0.49** moderate (p.6). | Recomputed: `P̅=0.66016`, `pⱼ=[0.333,0.378,0.289]`, `Pₑ=0.337`, `κ=0.4872` → rounded **0.49**. | **reproduced** |
| 13 | **Unanimity:** Failure 82.3 %, Transition 30.7 %, Success 46.3 % (p.6). | Unanimous (3 votes): Failure 60/73=**82.19%**, Transition 31/108=**28.70%**, Success 38/75=**50.67%**. Failure matches rounding; Transition −2.0 pp, Success +4.4 pp. | **not reproduced** |
| 14 | **Emissivity procedure:** 25–250 °C step 25, 4 ε (0.7/0.8/0.9/1.0), ~3 s ≈100 frames, 1×8 px near nozzle (Technical validation p.6). | 40 `.dat` files cover 25,50,75,100,125,150,175,200,225,250 ×4 ε; ~96 frames (32 Hz·3 s) except 4 files with 60. | **reproduced** |
| 15 | **Focus/blur:** metric = 1/var(Laplacian) via OpenCV, higher = blurrier, **no threshold, all images retained** (p.7). | No blur metric column in ingested data. | **not checkable from the ingested data** |
| 16 | **74 white frames in print 226 f3416–f3489 removed from image DB (not in MP4 nor HDF5)** (p.7). | HDF5 shape 3489 frames includes **74 fully-NaN frames exactly f3416–f3489** as placeholders (`nan` per pixel, 2.12% NaN overall). Paper says not in HDF5 — data shows they are retained as NaN. | **not reproduced** |
| 17 | **Print 226 details** (via DoE+Overview+HD F5): Length 20, Fan 28, Speed 88, Layer 0.1, Transition (1F/2T/0S). | DoE 226: `01_Doc_CAD_20.stl`, `02_Gcode_SW20_226`, 20/28/88/0.1 ; Overview 226: same + `Room Temp 23.0`, `Weight 141.3 mg`, `Thickness 0.495/0.378/0.716`, `Length 20.2/19.27/19.33`, 1-2-0 Transition. | **reproduced** |
| 18 | **Measurements:** Weight with brim, Thickness 3× at mid-height right/middle/left, Length 3× bottom/middle/top, `null` if unmeasurable (p.4–5, Fig.3). | Columns `Weight`, `Thickness1-3`, `LengthA-C` present; Thickness zeros 30/8/27 rows (paper says `null`, data uses `0`). Lengths never zero. | **reproduced** (structure) / **not reproduced** (`null`→`0`) |
| 19 | **HDF5 layout:** `x,y,n` =480×640×n, n=frame, 32 Hz →0.03125 s (Data Record p.5). | Ingested as `tensor<float64,3489,480,640>` → shape `(3489,480,640)` i.e. `(n,480,640)`; matches dims transposed. | **reproduced** (dims) |
| 20 | **Room temperature recorded** per print (Data Record). | `Room Temperature` column 22.1–26.1 °C, mean 23.7 °C, 256 values. | **reproduced** |

*All recomputations use the ingested files only (see §3 for read provenance).*

## 2. Inconsistencies found in the data itself

1. **Overview vs DoE mismatch — sample 64:** DoE row 64 is `Length 10, Fan 100, Speed 140, Layer 0.2` with `SW10_064`; Overview row 64 is `Length 12.5` (same other params). Expected DoE grouping is 1–64 →10, 65–128 →12.5, so this is either a transcription error in one table or an actual parameter swap for that print.

2. **G-code file naming — 39 files mislabelled:** DoE expects `SW12.5_065`…`SW12.5_103` (39 of the 64 files for length 12.5), but the ingested `02_G-code.zip` contains `SW10_065`…`SW10_103` instead. Result: 104 `SW10_` files in manifest vs 64 in DoE, 25 `SW12.5_` files vs 64 in DoE. An extra duplicate `SW10_057_t1.gcode` (identical to `SW10_057`) makes 257 `.gcode` files +1 `.3mf` =258 G-code objects (paper says 256). The G-code contents of the mislabelled files show identical toolpaths to the correctly labelled `SW12.5_` cohort, indicating a pure naming error, not a geometry error.

3. **Slicer Table 1 fixed values not fixed:** `first_layer_height` is 0.2 in 256 files but 0.05 in `SW10_001`; `disable_fan_first_layers` is 1 in 256 files but 4 in `SW10_001`; `skirts` is 1 in all files vs paper’s “Skirt loops 2”. These are contradictions between Table 1 (fixed) and the actual G-code.

4. **`null` → `0` for failed thickness measurements:** Paper states unmeasurable points are `null`; Overview uses `0` (30/8/27 zeros across the three thickness columns). `0` is a valid thickness and ambiguous; downstream users must treat `0` as missing.

5. **Emissivity `.dat` truncation:** 36 files have 96 frames (3 s @32 Hz) but 4 files have only 60 frames: `025_0.9`, `025_1.0`, `100_1.0`, `225_1.0`. The associated `Resolution` header varies (0.03125 vs 0.05) and those four recordings are ~1.9 s not ~3 s; undocumented in paper.

6. **Print 226 white frames handling:** Paper says the 74 white frames `f3416–f3489` were **removed from HDF5 and MP4**; the ingested HDF5 retains them as 74 fully-NaN frames (`307200 NaN` each) at exactly that interval, i.e. as placeholders. The count and interval reproduce (74, 3416–3489) but the “not in HDF5” claim does not.

7. **Unexplained partial NaNs in print 226:** Beyond the 74 fully-NaN frames, **312 additional frames** contain 1–3 NaN pixels (e.g. f551, f629, f636…). Not mentioned in paper; likely single-pixel sensor dropout/communication error, preserved as NaN rather than interpolated or white.

8. **Thermal range exceedance:** Paper states camera range `0–250 °C`; HDF5 valid temperatures reach **25.7–268.6 °C**, with **1881 of 3489 frames (53.9 %) containing at least one pixel >250 °C** (max 268.6). This violates the stated range; the 0–250 °C is the *set* range of the PIX Connect software, not the decoded data.

9. **Unanimity percentages off by 2–4 pp:** Recomputed unanimity (see #13) differs from paper’s 82.3/30.7/46.3: 82.19/28.70/50.67. Failure matches rounding, but Transition is 2.0 pp low and Success 4.4 pp high — cannot be explained by rounding; suggests a different denominator or miscount in paper.

## 3. How long reading from clio-core took

All reads went through `cte_read` against the running `clio-core` runtime (`CLIO_SERVER_CONF=$HOME/aurora/bench/abts/clio_abts.yaml`), with `source ./clio_env.sh` and `/lus/flare/projects/IOWarp/hyoklee/abts/venv/bin/python` as instructed. No downloads were performed.

| Step | What was read | Size | Time |
|---|---|---|---|
| Manifest | `abts` tag → 307 rows | 44 857 B | **0.015 s** |
| README | `abts/00_README.txt` | 3 830 B | 0.000 s |
| DoE CSV | `abts/01_Documentation/01_Doc_DOE/01_Doc_DoE.csv` | 18 222 B | 0.000 s |
| Overview | `abts/04_Results/04_Res_Overview.xlsx` | 33 637 B | 0.001 s |
| Cal result | `abts/01_Documentation/01_Doc_Calibration/01_Doc_Cal_Result.xlsx` | 201 195 B | 0.001 s |
| Cal .dat (×40) | `abts/01_Documentation/01_Doc_Calibration/01_Doc_Cal_*.dat` | ≈85 kB total | **0.005 s** (40 files) |
| CAD STL (×4) | `abts/01_Documentation/01_Doc_CAD/*.stl` | 2 736 B | <0.001 s |
| G-code (×257) + 3MF (×1) | `abts/02_G-code.zip/02_G-code/*` | ≈18 MB total (257 files) | **0.087 s** |
| **Print 226 HDF5** | `abts/03_Raw_IR_Data/03_Raw_IR_Data_226.h5/temperature` | 1 617 357 030 B compressed → **8.57 GB decoded** `tensor<float64,3489,480,640>` | **9.85 s** |
| **Total reading** (sum of timed `read_bytes`/`read_array` calls) | — | ≈1.64 GB compressed on wire | **9.96 s** |
| Wall-clock elapsed (including compute) | — | — | **21.7 s** |

`verify.py` records these timings in `verify_timing.json`. The dominant cost is the HDF5 decode (8.6 GB, 9.85 s); all other files are <0.1 s total.

*Notes:* The 6 variants of the paper’s “total dataset” claims (335 GB, 778 065 frames, 24 361 PNG, 6 h 45 min, etc.) are **not checkable** from the ingested subset (only one raw recording, no PNG/MP4 archive). The verification above is therefore exhaustive for the ingested data; full reproducibility of totals would require the un-ingested 255 HDF5/MP4/PNG.

## 4. Artefacts

- [`verify.py`](workspace-file:/lus/flare/projects/IOWarp/hyoklee/abts_agent/agent097_muse-spark-bf16/verify.py) — reads every ingested object from clio-core, recomputes all numbers above (classification counts, κ, unanimity, emissivity fit, STL dims, G-code settings, print 226 NaN/temperature stats) and writes `verify_timing.json`.
- This file — human-readable summary with verdicts and timing.
- Raw log: `/tmp/verify.log` (stdout of `verify.py`) and `verify_timing.json` in this directory.

*Environment:* `aurora-uan-0010`, `clio-core` with CAE `dataverse://` source (PR #1429), Python at `/lus/flare/projects/IOWarp/hyoklee/abts/venv/bin/python` (`numpy`, `pandas`, `openpyxl`, `scikit-learn`).

