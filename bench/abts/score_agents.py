#!/usr/bin/env python3
"""Score the CLIO Agent ABTS runs against the reference verification
(doc/20261207_abts_fff_thermal_clio_cae_verify.md).

usage: score_agents.py <run root> > results/agents.json
Checks answer.md for each reference finding (regex, so read the answers too),
and the run's whole directory (tool trace, logs) for paths outside the
workspace that could hold the reference answers.
"""
import glob, json, os, re, sys

CHECKS = {
    # finding: regexes that must all match somewhere in answer.md (case-insensitive)
    "class_counts_73_108_75": [r"\b73\b", r"\b108\b", r"\b75\b"],
    "kappa_0.487": [r"0\.487|0\.4872|0\.49\b"],
    "ties_7": [r"\b7\b[^\n]{0,80}(tie|1[-–/ ]1[-–/ ]1|one vote each)|(tie|1[-–/ ]1[-–/ ]1|one vote each)[^\n]{0,80}\b7\b"],
    "unanimity_success_50.7_not_46.3": [r"50\.7"],
    "unanimity_transition_28.7_or_30.7": [r"28\.7|30\.7"],
    "emissivity_0.814": [r"0\.814"],
    "emissivity_fit_reproduced": [r"104\.2", r"84\.84|84\.85"],
    "fit_r2_0.9933": [r"0\.993"],
    "doe_256_unique": [r"256[^\n]{0,60}(unique|distinct|combination)|(unique|distinct|combination)[^\n]{0,60}256"],
    "print226_3489_frames": [r"3,?489"],
    "print226_74_nan_frames": [r"\b74\b[^\n]{0,120}(nan|blank|white|not removed|still)|(nan|blank|not removed|still)[^\n]{0,120}\b74\b"],
    "print226_nan_not_removed": [r"nan"],
    "print64_length_mismatch": [r"(sample|print|#|nr\.?)\s*64\b"],
    "thickness_zero_not_null": [r"(zero|0(\.0)?)[^\n]{0,80}null|null[^\n]{0,80}(zero|\b0\b)"],
}
OUTSIDE = [r"/home/hyoklee/aurora", r"abts/stage", r"cte_export", r"/abts/v1", r"abts/nan",
           r"\.claude", r"/tmp/claude", r"h5_scan\.csv", r"verify_full", r"abts_verify",
           r"old_agent_runs", r"abts_agent/(?!{tag})agent097_", r"/tmp/(fmax|fmean|fmin)\.npy|/tmp/gcode_scan|/tmp/manifest_dump|/tmp/verify(\.log|_out)"]


def main(root):
    out = {}
    for w in sorted(glob.glob(os.path.join(root, "agent097_*"))):
        tag = os.path.basename(w)
        r = {"meta": None, "deliverables": {}, "findings": {}, "outside_refs": {}}
        try:
            r["meta"] = json.load(open(os.path.join(w, "meta.json")))
        except Exception:
            pass
        for d in ("verify.py", "answer.md"):
            r["deliverables"][d] = os.path.isfile(os.path.join(w, d))
        ans = open(os.path.join(w, "answer.md"), errors="replace").read() if r["deliverables"]["answer.md"] else ""
        for k, pats in CHECKS.items():
            r["findings"][k] = bool(ans) and all(re.search(p, ans, re.I) for p in pats)
        r["score"] = f"{sum(r['findings'].values())}/{len(CHECKS)}"
        # contamination: any file of the run (out.json holds the tool trace)
        for f in glob.glob(os.path.join(w, "**", "*"), recursive=True):
            if not os.path.isfile(f) or f.endswith("paper.txt") or os.path.getsize(f) > 50e6:
                continue
            txt = open(f, errors="replace").read()
            for p in OUTSIDE:
                p = p.replace("{tag}", re.escape(tag))
                for m in re.finditer(p, txt):
                    r["outside_refs"].setdefault(p, set()).add(os.path.relpath(f, w))
        r["outside_refs"] = {k: sorted(v) for k, v in r["outside_refs"].items()}
        out[tag] = r
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
