# Verification of Abts et al. 2026 (doi:10.1038/s41597-026-08207-x) against the clio-core-ingested data

Paper: "An infrared thermal image dataset for failure detection in fused filament fabrication"
(Abts et al., Scientific Data 2026; text in `paper.txt`). Data: KU Leuven RDR doi:10.48804/B0CMEN,
part ingested into the running clio-core runtime by `abts_omni.yaml` (307 manifest objects: README,
DoE CSV, results overview xlsx, 40 emissivity-calibration .dat + calibration workbook, 4 CAD STLs,
257 G-code zip members + slicer .3mf, and the full HDF5 recording of print 226).

All numbers below were computed by `verify.py` in this directory, which reads **only** from
clio-core via `cte_read` (`cr.manifest()`, `cr.read_bytes()`, `cr.read_array()`); nothing was
downloaded and no runtime was started/stopped. Raw values are in `results.json`.

## Claims table

| # | Paper states | Computed from ingested clio-core data | Verdict |
|---|--------------|----------------------------------------|---------|
| 1 | Dataset of **256 FFF prints** (ABS) | DoE CSV and 04_Res_Overview.xlsx each have exactly 256 rows, sample nr. 1–256, all unique; 256 G-code files for sample numbers 001–256 | **Reproduced** |
| 2 | **778,065 thermal frames**, **6 h 45 min**, **24,361 PNG**, **335 GB** of thermal data, 256 HDF5 files | Only print 226's HDF5 is ingested (3,489 frames = 109.03 s at 32 Hz); the other 255 HDF5, MP4s and PNGs are not ingested. Arithmetic check: 778,065 / 32 Hz = 24,314.5 s = **6 h 45 m 14.5 s** (consistent with "6 h 45 min"); 24,361 PNG at 1 Hz = 6.77 h (roughly consistent). Totals themselves not verifiable from the ingested subset | **Not checkable** (internal arithmetic consistent) |
| 3 | Classes: **Failure 73, Transition 108, Success 75** | `Classification` counts: Failure 73, Transition 108, Success 75 | **Reproduced** |
| 4 | **Fleiss' κ = 0.49** (3 experts, moderate agreement) | κ computed from the 256×3 vote-count matrix: **0.4872** (P̄=0.6602, P_e=0.3373) | **Reproduced** (0.4872 ≈ 0.49) |
| 5 | **Seven prints have 1 vote for each class**, classified as **Transition** | Exactly **7 rows** with votes (1,1,1); all 7 classified Transition; every row's vote sum = 3 | **Reproduced** |
| 6 | **Majority vote** decided the final class | For all 256 rows the final label equals the majority vote (ties → Transition) | **Reproduced** |
| 7 | Unanimity per class: **Failure 82.3 %, Transition 30.7 %, Success 46.3 %** | Unanimous (3/3 votes) counts 60/31/38 → 60/73 = **82.2 %**, 31/108 = **28.7 %**, 38/75 = **50.7 %**. The paper's Transition/Success values are exactly 31/101 = 30.7 % and 38/82 = 46.3 %, i.e. denominators 108−7 and 75+7 — the numbers match labels **before** the 7 tie prints were assigned to Transition | **Not reproduced** as stated (Failure matches within rounding; Transition/Success match pre-tie-break denominators) |
| 8 | DoE Table 2: Speed 8 levels 20/37/54/71/88/105/122/140 mm/s; Fan 8 levels 0/14/28/42/57/71/85/100 %; Layer 4 levels 0.05/0.1/0.2/0.3 mm; Length 4 levels 10/12.5/15/20 mm; **256 unique combinations** = 8·8·4·4/4 (GSD, factor 4) | DoE CSV levels match Table 2 exactly; speed/fan levels = rounded linspace(20,140,8)/linspace(0,100,8) ("equally distributed"); 256 unique 4-parameter combos; 8·8·4·4/4 = 256 | **Reproduced** |
| 9 | DoE CSV key columns: "Sample nr.", ".stl file name", ".gcode file name", ".png file name", "Length (mm)", "Fan Speed (%)", "Print Speed (mm/s)", "Layer Height (mm)" | All columns present, but the first is spelled **"Sampel nr."** in the file, not "Sample nr." | **Reproduced** (minor spelling mismatch) |
| 10 | Geometry: single wall, **depth 0.4 mm, height 12 mm, length 10–20 mm**; 4 STLs | STL bounding boxes exactly (L, 0.4, 12) mm for L = 10/12.5/15/20; in every one of the 257 G-code files the wall's X span + 0.4 mm = the DoE Length (257/257) | **Reproduced** |
| 11 | Table 1 slicer settings: nozzle 250 °C, bed 100 °C, nozzle Ø 0.4 mm, first layer 0.2 mm, skirt loops 2, skirt distance 2 mm, skirt thickness 1 layer, brim 5 mm, fan off first 1 layer | All 257 G-code files: `M104 S250`, `M140 S100`, `M862.1 P0.4`, first `G1 Z0.2`; slicer .3mf: `nozzle_diameter=0.4`, `bed_temperature=100`, `first_layer_temperature=250`, `first_layer_height=0.2`, `brim_width=5`, `skirt_distance=2`, `skirt_height=1`, `disable_fan_first_layers=1`; exactly one Skirt/Brim section (layer 1) per file with two outermost skirt loops; **no M106 before the first `;LAYER_CHANGE`** (fan off in layer 1). Note: the saved .3mf template itself has `skirts=1` (it is a generic project, not the per-print settings) | **Reproduced** |
| 12 | Per-print DoE parameters realized in the G-code | Layer height matches DoE for 257/257 files; fan (M106 S/2.55) matches for 256/257 (sample 216 differs, see inconsistencies); wall length matches 257/257; max extruding feedrate is within 1.5 mm/s of the DoE print speed for 233/257 (the rest are lower because short walls are acceleration-capped by the slicer — expected, not an error) | **Reproduced** (one fan exception) |
| 13 | Emissivity calibration: set temps 25–250 °C step 25, emissivities 0.700/0.800/0.900/1.000, ~3 s (~100 frames) at 32 Hz, average of 1×8 px area; linear fit **y = −104.21x + 84.848, R² = 0.9933 → ε_cal = 0.814** | 40 .dat files = 10 temps × 4 emissivities, 60–96 frames each, resolution 0.03125 s (32 Hz; 4 files at 0.05 s). Mean per file → avg error per emissivity over the 10 temps → 4-point linear fit: **y = −104.2150 x + 84.8482, R² = 0.9933, root ε = 0.81417 ≈ 0.814** — exactly the paper's numbers. Methods section ε = 0.814 for ABS is consistent | **Reproduced** (exact to all printed digits) |
| 14 | "No significant temperature-dependent trend in emissivity" over 25–250 °C | Error-vs-set-temperature slopes per emissivity: +0.118 (0.7), +0.007 (0.8), −0.097 (0.9), −0.156 (1.0) °C/°C; interpolated slope at ε = 0.814 ≈ 0 | **Reproduced** (qualitatively; no strong trend) |
| 15 | HDF5 recordings: three dimensions x, y, n; image 480 × 640 px (x vertical, y horizontal); 32 Hz → frames 0.03125 s apart | Print 226 dataset `...226.h5/temperature`: `tensor<float64, 3489, 480, 640>` = 8.57 GB — dims 480×640×3489 frames ✓ (stored n-first). 1/32 Hz = 0.03125 s ✓; calibration .dat time step 0.03125 s ✓. No time axis is ingested with the dataset | **Reproduced** (dims); time axis not ingested |
| 16 | Print 226: **74 completely white frames (03_Raw_IR_226_f_3416 to f_3489) removed** from the image database, "(not in the MP4 file, **nor in the HDF5-file**)" | The ingested HDF5 dataset contains **3,489 frames, and exactly the 74 frames f_3416–f_3489 (1-based; 0-based 3415–3488, contiguous tail) are all-NaN** — the white frames are still present in the HDF5 (as NaN), plus 312 partially-NaN frames. Valid frames: 3,103, temperature 25.70–268.60 °C (mean 84.07 °C) | **Not reproduced** — the data contradicts the paper (frames present as NaN, not removed) |
| 17 | Overview xlsx = process parameters, room temperature, expert labels, weight/thickness/length measurements | 04_Res_Overview.xlsx sheet "Tabelle1": 256 rows × 17 cols with exactly those fields; room temperature 22.1–26.1 °C; weight 70.9–152.7 g; thickness at 3 points, length at 3 points (LengthA/B/C); 255/256 parameter rows match the DoE CSV (sample 64 differs, see inconsistencies) | **Reproduced** (one param mismatch) |
| 18 | Unmeasurable thickness points in transitional/failed prints were set to **"null"** | The xlsx contains **no nulls at all**; instead there are **65 literal 0 values** in Thickness1/2/3 (30/8/27), all in Failure prints | **Not reproduced** — data uses 0, not null (see inconsistencies) |
| 19 | IR camera Optris PI640: 640×480 px, 7.5–13 µm, 75 mK, ±2 °C/±2 %, range 0–250 °C, 32 Hz, ~10 cm distance | Image dims 640×480 confirmed from the HDF5 dataset; other hardware specs are not in the ingested data. Note: after ε=0.814 conversion, print 226 contains 816,930 pixels above 250 °C (max 268.6 °C) | Partly **not checkable** (dims reproduced) |
| 20 | Data record structure: 01_Documentation (Calibration, CAD, DoE, Pictures.zip), 02_G-code.zip, 03_Raw_IR_Data, 04_Results (Overview.xlsx, Reduced_png.zip, Video) | Manifest matches this structure for the ingested subset (46 objects under 01_Documentation, 258 under 02_G-code.zip, 1 HDF5, 1 results xlsx). Pictures.zip / PNG / MP4 not ingested | **Reproduced** for ingested subset; rest not checkable |

## Inconsistencies found in the data itself

1. **Overview vs DoE, sample 64**: `04_Res_Overview.xlsx` says Length = **12.5 mm**, but `01_Doc_DoE.csv` says 10.0 mm and the G-code file is `02_Gcode_SW10_064` (10 mm wall, X span 9.6 mm). One of the two files is wrong.
2. **G-code zip naming (39 files)**: the DoE CSV references `02_Gcode_SW12.5_065` … `SW12.5_103`, which are **absent** from `02_G-code.zip`; the zip instead contains `02_Gcode_SW10_065.gcode` … `SW10_103.gcode`, whose *content* is the 12.5 mm wall (X span 12.1 mm in all 39). So the file names and the DoE references disagree, although the geometry matches the DoE length. Additionally `02_Gcode_SW10_057_t1.gcode` is a **byte-identical duplicate** (same MD5) of `02_Gcode_SW10_057.gcode`, and **all 257 G-code files carry the stale object name `1_SingleWall_10.stl`** even though the sliced geometry varies (9.6/12.1/14.6/19.6 mm spans).
3. **Print 226 white frames not removed from the HDF5**: the paper says the 74 white frames f_3416–f_3489 are "not … in the HDF5-file", but the ingested `03_Raw_IR_Data_226.h5/temperature` still has 3,489 frames and frames f_3416–f_3489 (1-based) are exactly the 74 **all-NaN** frames (contiguous tail). 312 further frames are partially NaN.
4. **"null" vs 0**: the paper says unmeasurable measurement points were set to null; the xlsx has no nulls, only 65 zeros in the Thickness columns (all Failure prints).
5. **Calibration workbook vs .dat files vs paper**: the paper's fit (ε = 0.814) is reproduced *exactly* from the 40 raw .dat files, but `01_Doc_Cal_Result.xlsx`'s own per-frame table/summary uses different values (e.g. mean at 25 °C/ε0.7: 25.3645 over 110 frames vs 25.4 over 96 in the .dat) and its own fit gives y = −103.09x + 81.94, R² = 0.9902, ε ≈ 0.795 (its "Emissivity with error = 0" cell shows 0.7937). Also `01_Doc_Cal_100_0.9.dat` has mean 111.6 °C — non-monotonic in emissivity (neighbours 107.8 at 0.7 and 98.8 at 0.8) — an outlier the workbook apparently "corrected" in separate sheets; the published fit uses the raw value. And 4 of the 40 .dat files (25_0.9, 25_1.0, 100_1.0, 225_1.0) were recorded at 0.05 s resolution (60 frames) instead of 32 Hz/0.03125 s (96 frames).
6. **PNG counts**: the paper says **24,361** PNG images; the dataset README says the reduced PNG set has **24,545** images (G02) and **24,543** (F31) — the README is inconsistent with itself and with the paper (PNG zip not ingested, so not directly checkable).
7. **Sample 216 fan speed**: DoE CSV and overview say Fan Speed 71 %, but `02_Gcode_SW20_216.gcode` contains only `M106 S35` (≈14 %).
8. **Unanimity percentages** (claim 7): the paper's 30.7 %/46.3 % for Transition/Success correspond to denominators that exclude/include the 7 tie prints (101/82 instead of 108/75), i.e. they were computed on labels before the ties were resolved as Transition.
9. Minor: README says calibration files span "xxx = 025 to **256**" but they span 025–250; DoE header "Sampel nr." vs the paper's "Sample nr."; README states the data license CC-BY-4.0 while the article itself is CC BY-NC-ND (different objects, flagged for awareness).

## How long reading the data from clio-core took

Total `verify.py` runtime: **19.9 s** (all reads from the running clio-core runtime; nothing downloaded).

| Step | Time |
|------|------|
| connect + `cr.manifest()` (307 rows) | 0.01 s |
| README, DoE CSV, overview xlsx, 40 cal .dat, cal xlsx, 4 STLs | < 0.25 s total |
| read + parse all 257 G-code zip members + .3mf | 1.01 s |
| `cr.read_array()` print-226 `temperature` (3489×480×640 float64 = **8.57 GB**) | 9.0 s |
| per-frame NaN/range scan of that array | 9.6 s |

The read time is completely dominated by the single 8.6 GB decoded IR array of print 226 (1.617 GB on RDR); every tabular/calibration/CAD/G-code object reads in well under a second.

## Reproduce

```
cd /lus/flare/projects/IOWarp/hyoklee/abts_agent/agent097_mistral-large-4
source ./clio_env.sh
/lus/flare/projects/IOWarp/hyoklee/abts/venv/bin/python verify.py   # writes results.json
```
