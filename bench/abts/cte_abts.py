#!/usr/bin/env python3
"""Read the ABTS data back out of clio-core after `clio-cae omni/abts_2026.omni.yaml`.

  cte_abts.py export <dir>     write every binary object of tag prefix "abts" to
                               <dir>/<path> (the dataset's own layout), so
                               abts_verify.py runs on bytes read from CTE
  cte_abts.py frames226 <csv>  per-frame statistics of print 226's temperature
                               array, read from CTE

Needs bench/abts/clio_env.sh sourced (clio-core bin/ and bench/golf on PYTHONPATH).
"""
import os
import sys
import time

import numpy as np

import cte_golf as cg


def export(out):
    rows = cg.manifest("abts")
    n = b = 0
    for r in rows:
        if r["path"].endswith(".h5") and r["member"] == "":
            continue  # HDF5 datasets live in their own tags, see frames226
        data = cg.read_bytes(r["tag"])
        p = os.path.join(out, r["path"] + ("/" + r["member"] if r["member"] else ""))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(data)
        n += 1; b += len(data)
    print(f"exported {n} objects, {b} bytes from CTE to {out}")


def frames226(out_csv):
    names = [t for t in cg.tags(r"abts/.*226.*") if t.endswith("temperature")]
    print("tags:", names)
    t0 = time.time()
    a = cg.read_array(names[0])
    print(f"read {a.shape} {a.dtype} ({a.nbytes / 1e9:.2f} GB) from CTE in {time.time() - t0:.1f} s")
    flat = a.reshape(a.shape[0], -1)
    mean, mx, mn = flat.mean(1), flat.max(1), flat.min(1)
    p99 = np.percentile(flat[:, ::7], 99, axis=1)
    std = flat.std(1)
    with open(out_csv, "w") as f:
        f.write("frame,mean,min,max,p99,std\n")
        for i in range(a.shape[0]):
            f.write(f"{i + 1},{mean[i]:.3f},{mn[i]:.3f},{mx[i]:.3f},{p99[i]:.3f},{std[i]:.3f}\n")
    print("frames 3405-3420:", [(i + 1, round(float(mean[i]), 1), round(float(std[i]), 2)) for i in range(3404, 3420)])
    print("last 3:", [(i + 1, round(float(mean[i]), 1), round(float(std[i]), 2)) for i in range(a.shape[0] - 3, a.shape[0])])


if __name__ == "__main__":
    {"export": export, "frames226": frames226}[sys.argv[1]](sys.argv[2])
