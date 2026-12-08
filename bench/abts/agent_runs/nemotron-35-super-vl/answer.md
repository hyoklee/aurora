# Verification of Abts et al. (Scientific Data 2026) Claims

**Paper:** "An infrared thermal image dataset for failure detection in fused filament fabrication"
**DOI:** 10.1038/s41597-026-08207-x
**Data:** KU Leuven RDR, doi:10.48804/B0CMEN
**Ingested data:** clio-core runtime (307 objects under tag prefix `abts`)
**Verification method:** All data read from clio-core via `cte_read.py`; no downloads.

---

## 1. Claims Verification Table

| # | Claim (paper) | Computed from clio-core data | Verdict |
|---|---------------|------------------------------|---------|
| 1 | Design of Experiments: 256 unique combinations from a GSD-reduced 8×8×4×4 factorial (4 lengths × 8 fan speeds × 8 print speeds × 4 layer heights, ÷4) | 256 rows, 256 unique (Length, Fan Speed, Print Speed, Layer Height) combinations. Levels: Length {10, 12.5, 15, 20}, Fan {0,14,28,42,57,71,85,100}, Speed {20,37,54,71,88,105,122,140}, Layer {0.05,0.1,0.2,0.3}. Full factorial = 1024, GSD reduction = 4.0×. | **Reproduced** |
| 2 | Quality-class counts: Failure 73, Transition 108, Success 75 (total 256) | Failure=73, Transition=108, Success=75, Total=256. All 256 samples have exactly 3 expert votes. | **Reproduced** |
| 3 | Inter-expert agreement: Fleiss' κ = 0.49 (moderate agreement) | Fleiss' κ = 0.4872 (N=256 subjects, n=3 raters, k=3 categories; P̄=0.6602, P̄ₑ=0.3373). Rounds to 0.49. | **Reproduced** |
| 4 | Seven prints have 1 vote for each class, classified as Transition | 7 prints with (1,1,1) votes: samples 8, 32, 41, 42, 114, 140, 190. All classified as Transition. | **Reproduced** |
| 5a | Unanimity: Failure 82.3% | 60/73 = 82.2% | **Reproduced** (minor rounding, 0.1 pp) |
| 5b | Unanimity: Transition 30.7% | 31/108 = 28.7% | **Not reproduced** (2.0 pp discrepancy) |
| 5c | Unanimity: Success 46.3% | 38/75 = 50.7% | **Not reproduced** (4.4 pp discrepancy) |
| 6a | Emissivity linear fit: y = −104.21x + 84.848 | Pooled fit across all 40 calibration files (10 temperatures × 4 emissivities): error = −104.21 × emissivity + 84.848. Exact match. | **Reproduced** |
| 6b | Emissivity: ε_cal = 0.814 | Zero-crossing of fit: 0.8142 | **Reproduced** |
| 6c | Emissivity fit: R² = 0.9933 | Pooled fit R² = 0.6441. Per-temperature fits have R² ≈ 0.99 for most temperatures (50–250 °C), suggesting the paper may have reported a per-temperature R² rather than the pooled fit's R². | **Not reproduced** (0.6441 vs 0.9933) |
| 7 | Print 226: 74 white frames (f_3416–f_3489) removed from the HDF5 file | 74 frames at 0-indexed positions 3415–3488 are present in the HDF5 as **all-NaN** frames. They were **not removed**; they are stored as NaN values. | **Not reproduced** (inconsistency) |
| 8 | HDF5 dimensions: 480 × 640 pixels at 32 Hz | Array shape (3489, 480, 640) = (n_frames, height, width). 3489 frames at 32 Hz = 109 s ≈ 1.8 min. | **Reproduced** |
| 9 | Thermal camera range: 0–250 °C | Valid data in print 226 spans 25.70 °C to **268.60 °C**, exceeding the stated 250 °C upper bound. | **Not reproduced** (inconsistency) |

### Claims NOT checkable from ingested data

- Total of 778,065 thermal image frames across all 256 prints (only print 226's raw IR is ingested)
- 24,361 PNG images / 335 GB of thermal data (PNG archive and other 255 raw HDF5 files are not ingested)
- 6 hours 45 minutes of total recording time (only print 226's duration can be computed: ~1.8 min)
- MP4 videos (not ingested)

---

## 2. Inconsistencies Found in the Data

### Inconsistency 1: Emissivity calibration R² misreported

The paper states the pooled linear fit of temperature error vs. emissivity has R² = 0.9933. Reading all 40 calibration `.dat` files from clio-core and computing the same pooled fit (error = −104.21 × emissivity + 84.848 — slope and intercept match the paper exactly) yields **R² = 0.6441**.

The discrepancy arises because the error vs. emissivity relationship is strongly confounded by temperature: at low temperatures (25 °C) emissivity has almost no effect on error, while at high temperatures (200–250 °C) it has a large effect. Pooling all temperatures into one fit produces substantial unexplained variance. The per-temperature fits do have R² ≈ 0.99 for most temperatures (50–250 °C), so the paper's 0.9933 likely reflects a per-temperature fit rather than the pooled fit it describes.

### Inconsistency 2: Print 226 "white frames" were not removed from the HDF5

The paper states: "74 completely white frames were identified in print 226 (from 03_Raw_IR_226_f_3416 to 03_Raw_IR_226_f_3489) and removed from the image database (not in the MP4 file, nor in the HDF5-file)."

Reading the ingested HDF5 temperature array (shape 3489 × 480 × 640, float64, 8.57 GB) reveals that frames at 0-indexed positions **3415–3488** (corresponding to the paper's f_3416–f_3489, 74 frames) are **present as all-NaN frames**. They were not removed from the HDF5; they are stored as NaN values. This also means 2.1% of all pixels in the array are NaN.

Additionally, 312 frames have partially NaN pixels (some pixels NaN, others valid), and 211 consecutive frame pairs are exact duplicates (e.g., frames 3410–3414 are identical).

### Inconsistency 3: Temperature exceeds stated camera range

The paper states the Optris PI640 camera has a thermal range of 0–250 °C. The valid (non-NaN) temperature data in print 226 reaches a maximum of **268.60 °C**, exceeding the stated upper bound. This could reflect uncalibrated raw sensor values, but it is inconsistent with the stated 0–250 °C range.

### Inconsistency 4: Unanimity percentages

The paper reports unanimity of 30.7% for Transition and 46.3% for Success. Computed from the ingested results spreadsheet: 28.7% for Transition (31/108) and 50.7% for Success (38/75). The Failure unanimity (82.2% vs 82.3%) is consistent within rounding.

---

## 3. Time to Read Data from clio-core

| Object | Size | Read time |
|--------|------|-----------|
| Manifest (307 objects) | — | 0.01 s |
| DoE CSV (01_Doc_DoE.csv) | 18 KB | 0.00 s |
| Results overview (04_Res_Overview.xlsx) | 34 KB | 0.00 s |
| 40 calibration .dat files | ~100 KB | 0.01 s |
| Print 226 HDF5 temperature array | 8.57 GB (3489 × 480 × 640 float64) | 9.07 s |
| **Total** | — | **9.09 s** |

The HDF5 array read (9.07 s) dominates the total time. All metadata/table reads are effectively instantaneous (<0.02 s combined).

---

## 4. Summary

- **6 of 9 checkable claims are reproduced** (DoE structure, class counts, Fleiss' κ, 7 one-vote-per-class prints, emissivity slope/intercept/ε_cal, HDF5 dimensions)
- **3 claims are not reproduced** (emissivity R² = 0.6441 vs 0.9933; print 226 white frames present as NaN rather than removed; max temperature 268.60 °C exceeds 0–250 °C range)
- **2 unanimity percentages show discrepancies** (Transition 28.7% vs 30.7%; Success 50.7% vs 46.3%)
- **Total clio-core read time: ~9.1 seconds**, dominated by the 8.57 GB HDF5 array