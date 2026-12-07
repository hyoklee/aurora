#!/usr/bin/env python3
"""Find blanked (NaN) or saturated frames in every raw IR recording without
downloading the recordings: read one chunk column (the chunk at the image
centre, through all frames) of `temperature` over HTTP range requests.

usage: h5_remote_nanscan.py <dataset.json> <out.csv> [file names...]
"""
import csv, json, sys, time
import numpy as np
import h5py
import h5_remote_scan as s

s.PAGE = 1 << 16


def main():
    ds = json.load(open(sys.argv[1]))
    files = sorted((f["dataFile"] for f in ds["data"]["latestVersion"]["files"]
                    if f.get("directoryLabel") == "03_Raw_IR_Data"), key=lambda f: f["filename"])
    want = set(sys.argv[3:])
    out = open(sys.argv[2], "w", newline="")
    w = csv.writer(out)
    w.writerow(["file", "frames", "nan_frames", "first_nan", "last_nan", "patch_min", "patch_max",
                "patch_mean", "frames_ge_249C", "bytes_read", "requests", "seconds"])
    for f in files:
        if want and f["filename"] not in want:
            continue
        t0 = time.time()
        rf = s.RangeFile(s.resolve(f["id"]), f["filesize"])
        with h5py.File(rf, "r") as h:
            o = h["temperature"]
            cy, cx = o.chunks[1], o.chunks[2]
            y0 = (o.shape[1] // 2 // cy) * cy
            x0 = (o.shape[2] // 2 // cx) * cx
            p = o[:, y0:y0 + cy, x0:x0 + cx].reshape(o.shape[0], -1)
        nan = np.isnan(p).all(1)
        idx = np.flatnonzero(nan) + 1
        v = p[~nan]
        w.writerow([f["filename"], p.shape[0], int(nan.sum()),
                    int(idx[0]) if len(idx) else "", int(idx[-1]) if len(idx) else "",
                    round(float(np.nanmin(v)), 2), round(float(np.nanmax(v)), 2),
                    round(float(np.nanmean(v)), 2), int((v.max(1) >= 249).sum()),
                    len(rf.pages) * s.PAGE, rf.requests, round(time.time() - t0, 1)])
        out.flush()
        print(f["filename"], p.shape[0], int(nan.sum()), rf.requests, round(time.time() - t0, 1), flush=True)
        time.sleep(0.3)


if __name__ == "__main__":
    main()
