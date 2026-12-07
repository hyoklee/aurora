# ABTS FFF infrared dataset: CAE ingest and verification of the paper's claims (2026-12-07)

Task: ingest the dataset of `doc/abts.pdf` (Abts et al., "An infrared thermal image
dataset for failure detection in fused filament fabrication", *Scientific Data* 2026,
doi:10.1038/s41597-026-08207-x) with CLIO CAE using `omni/abts_2026_manifest.yaml`,
identify the main claim, run experiments on the data and verify it.

**Status: work in progress** (committed early before a system maintenance window).
Items marked *pending* were still running.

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
  print 226. The CLI returned in 112 s; assimilation is asynchronous (*pending: CTE
  read-back and print-226 frame analysis with `bench/abts/cte_abts.py`*).
* The other 255 raw HDF5 files (347 GB) were not downloaded: `bench/abts/h5_remote_scan.py`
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
| print 226 white frames removed | f_3416–f_3489 | PNGs stop at f_3393, but the HDF5 has **3,489 frames**, i.e. it still runs to f_3489 | ⚠️ *pending*: frame statistics from CTE |
| total frames / duration / size | 778,065 / 6 h 45 min / 335 GB | *pending* (header scan at 200/256 files when committed) | — |

Other data issues found:

* Print 64: `Length` is 10 mm in `01_Doc_DoE.csv` and in its G-code name
  (`02_Gcode_SW10_064`) but 12.5 mm in `04_Res_Overview.xlsx`.
* `01_Doc_Cal_Result.xlsx` holds a stale cell "Emmissivity with error = 0: 0.7937";
  the published 0.814 comes from the averaged fit, which the raw files reproduce exactly.
* 65 thickness points are stored as 0 rather than null (paper: "set to null").

## 4. Files

* `omni/abts_2026.omni.yaml` — executable CAE OMNI; `bench/abts/clio_abts.yaml`, `clio_env.sh`
* `bench/abts/h5_remote_scan.py` — HDF5 header scan through range requests
* `bench/abts/abts_verify.py` — recomputes every number above
* `bench/abts/cte_abts.py` — reads the ingested objects back from clio-core
* `bench/abts/results/` — JSON report, partial HDF5 scan, PNG member list
