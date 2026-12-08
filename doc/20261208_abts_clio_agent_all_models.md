# ABTS FFF dataset: CLIO Agent 0.9.7 on all four ALCF models (2026-12-08)

Follow-up to `doc/20261207_abts_fff_thermal_clio_cae_verify.md`. The ABTS question is:
identify the main claims of Abts et al., *Scientific Data* 2026, verify them with the
data, and report inconsistencies. Here, CLIO Agent was given that task with each of the
four ALCF Tara models named in the newsletter.

**Result:**
- **mistral-large-4** wrote the best report, 14/14 reference findings. It found five
  real data issues that my own verification had missed, and a likely explanation for
  the unexplained 46.3 %.
- **muse-spark-bf16** scored 13/14, with two further real findings.
- **nemotron-35-super-vl** scored 11/14, with one wrong verdict.
- **beam-1.0-fp8** produced nothing in two tries.

All runs were clean: no run read the repo, my results, or another run.

## Setup

- **Data:** `omni/abts_2026.omni.yaml`, re-ingested with `clio-cae` into a private
  clio-core runtime (port 9713) after the maintenance outage. It holds 307 objects:
  tables, calibration, CAD, 257 G-code members and print 226's 8.57 GB `temperature`
  array. The CLI took 73 s.
- **Agent:** clio-agent 0.9.7.x (`~/.local/share/clio-dev`), run unattended with
  `clio-agent -q --workspace`. Each model gets:
  - its own agent home and a fresh workspace outside the repo
    (`/lus/flare/projects/IOWarp/hyoklee/abts_agent/agent097_<model>`);
  - the paper text, the OMNI, `cte_read.py` (a standalone CTE reader) and `prompt.txt`;
  - a Stop hook that re-drives the turn (at most 3 times) while `verify.py` or
    `answer.md` is missing;
  - a 120 s shell-command cap and a 75 min run cap.
- **Harness:** `bench/abts/run_agent_abts.sh <model>`.
- **Prompt:** `bench/abts/prompt.txt`. It asks for the claims table and the
  inconsistencies, and gives no hint of any finding.
- **Isolation:** while a run works, these are `chmod 000`, restored on exit:
  - my reference results, scripts and doc;
  - the staged and exported copies of the data;
  - the RDR cache, the scans and the v1 file;
  - every other run directory.

  Contamination check: each run's session trace (clio-agent `data/`, `state/`, with
  1,000–3,000 recorded `shell_bash` calls) was grepped for the repo, my results, the
  staged copies, `~/.claude`, `/tmp/claude*` and other runs' paths. There were **no
  hits**. The only `/tmp` files a run touched were ones it wrote itself during its own
  time window (muse `verify.log`; mistral `verify_out.txt`, `gcode_scan.pkl`, …).
- **Scoring:** `bench/abts/score_agents.py` regex-checks `answer.md` for 14 reference
  findings (`results/agents.json`). Every answer was also read in full, and each new
  claim was re-derived independently (below).

## Results

| model | wall | output tokens | verify.py | score | reference findings missed | wrong verdicts |
|---|---|---|---|---|---|---|
| **mistral-large-4** | 1,569 s | 85.8 k | 535 lines, runs in 19.9 s | **14/14** | none | none |
| muse-spark-bf16 | 767 s | 36.1 k | 393 lines | 13/14 | none in substance¹ | none |
| nemotron-35-super-vl | 224 s | 37.5 k | 313 lines | 11/14 | 1-1-1 ties counted but scorer regex missed²; print 64; 0-for-null | **R² "not reproduced"**³ |
| beam-1.0-fp8 | 450 s / 360 s | 13.0 k | — | 0/14 | no deliverables in 2 tries⁴ | — |

1. Muse reports 50.67 %, which the regex wanted as 50.7. The finding is there.
2. Nemotron lists the 7 tie prints (8, 32, 41, 42, 114, 140, 190), so its real score
   is 12/14.
3. Nemotron fitted the error against emissivity over all 40 (temperature, ε) points
   and got R² = 0.644. It then called the paper's R² = 0.9933 "misreported", probably a
   per-temperature value. The paper fits the 4 per-emissivity mean errors. That fit
   gives exactly −104.215x + 84.848, R² = 0.9933, the same slope and intercept nemotron
   itself got. This verdict is a false negative.
4. Try 1 ended the turn with the prose "I need to actually call shell_bash." Try 2
   (3 turns, Stop-hook re-drives) ended with a tool call written out as text. The same
   failure family was seen on IceCube and QICK.

Every model reproduced read times from clio-core of 9.0–9.9 s for the 8.57 GB print-226
array. The tables, calibration and 257 G-code files took under 1.1 s.

### New data issues found by the agents, independently confirmed

| finding | found by | my check |
|---|---|---|
| **39 G-code files misnamed:** the DoE names `02_Gcode_SW12.5_065`–`_103`, but the zip has `SW10_065`–`_103` (104 `SW10` files, only 25 `SW12.5`). Their geometry is the 12.5 mm wall | mistral, muse | ✅ wall length from the extruded moves (layers above Z = 1 mm, longer of the X/Y extents + 0.4 mm) equals the DoE length for **257/257** files; 39 file names ≠ DoE names |
| **Print 216's G-code fan is 14 %, the DoE says 71 %** (`M106 S35.7`) | mistral | ✅ the only fan mismatch of 257 files |
| `02_Gcode_SW10_057_t1.gcode` duplicates `SW10_057` byte for byte (257 G-code files for 256 prints) | mistral, muse | ✅ same MD5 |
| Print 001 was sliced differently: `first_layer_height = 0.05` (Table 1: 0.2) and `disable_fan_first_layers = 4` (Table 1: 1) | muse | ✅ the only such file |
| Every G-code has `skirts = 1`; Table 1 says skirt loops 2 | muse (mistral counted two loop paths) | ✅ setting is 1 in all files |
| Print 226: **312 partially-NaN frames** besides the 74 all-NaN ones | nemotron, muse, mistral | ✅ 312, with 1–245 NaN pixels each (muse's "1–3 pixels" is too low) |
| Print 226: **1,881 of 3,489 frames** have pixels > 250 °C, max 268.6 °C | muse (nemotron and mistral the max) | ✅ 1,881, 268.6 °C |
| Print 226 has identical consecutive frames | nemotron (211 pairs) | ✅ 241 identical pairs by my count (NaN-equal, excluding the NaN tail) |
| `01_Doc_Cal_100_0.9.dat` is non-monotonic in ε (mean 111.6 °C between 107.8 and 98.8), and 4 `.dat` files were recorded at 0.05 s (60 frames) | mistral (both), muse (frames) | ✅ frames (60–96, two sampling steps, in my report). The outlier was not re-checked |
| **Unanimity explained:** the paper's 30.7 % and 46.3 % are 31/101 and 38/82, i.e. denominators 108 − 7 and 75 + 7. This fits unanimity computed while the 7 tie prints were still labelled Success, before they were moved to Transition | mistral | ✅ arithmetic exact. A hypothesis: the deposited files (v1, v2) carry no such intermediate labels |

## Comparison with the earlier ALCF-model benchmarks

| task | nemotron | muse | beam | mistral |
|---|---|---|---|---|
| IceCube-7 Fig. 10 (2026-11-25) | ✅ 265 s | ✅ 405 s | ✅ 1,705 s | ✅ 2,677 s |
| ABTS claim verification (this run) | 12/14 real, 1 wrong verdict, 224 s | 13/14 real, 767 s | ✗ | **14/14 + 5 new issues**, 1,569 s |

On an open-ended "find what is wrong" task, the models differ more than on a fixed
figure. Mistral is slowest but most thorough: it read all 257 G-code files and
cross-checked every DoE parameter. Muse is the best speed/quality trade-off. Nemotron
is fast but accepts its own analysis choice over the paper's stated method. Beam
again fails to turn plans into tool calls.

## Files

- `bench/abts/run_agent_abts.sh`, `prompt.txt`, `cte_read.py`, `score_agents.py`
- `bench/abts/agent_runs/<model>/`: each run's `answer.md`, `verify.py`, `meta.json`
  and `out.json` (beam's first try in `beam-1.0-fp8_try1/`)
- `bench/abts/results/agents.json`: the scores
- `bench/abts/runs/clio_cae_omni_agent.log`: the re-ingest
