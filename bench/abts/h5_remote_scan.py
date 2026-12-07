#!/usr/bin/env python3
"""Header-only scan of the 256 raw IR HDF5 files of doi:10.48804/B0CMEN.

Each file's Dataverse download link is resolved once (303 -> presigned object
store URL) and h5py reads the file through HTTP range requests with a page
cache, so only the HDF5 metadata is fetched, not the 335 GB of frames.

usage: h5_remote_scan.py <dataset.json from /api/datasets/:persistentId> <out.csv> [ids...]
"""
import csv, json, sys, time, urllib.request, urllib.error
import h5py

HOST = "https://rdr.kuleuven.be"
PAGE = 1 << 18


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def resolve(file_id):
    op = urllib.request.build_opener(NoRedirect)
    try:
        op.open(f"{HOST}/api/access/datafile/{file_id}", timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307):
            return e.headers["Location"]
        raise
    raise RuntimeError("no redirect")


class RangeFile:
    """Read-only file object over HTTP range requests, cached in 1 MiB pages."""

    def __init__(self, url, size):
        self.url, self.size, self.pos, self.pages, self.requests = url, size, 0, {}, 0

    def _page(self, i):
        if i not in self.pages:
            lo, hi = i * PAGE, min(self.size, (i + 1) * PAGE) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
            for t in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        self.pages[i] = r.read()
                    break
                except Exception:
                    time.sleep(2 ** t)
            else:
                raise IOError(f"range {lo}-{hi} failed")
            self.requests += 1
        return self.pages[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n:
            i, off = divmod(self.pos, PAGE)
            b = self._page(i)[off:off + n]
            out += b; self.pos += len(b); n -= len(b)
        return bytes(out)

    def readinto(self, buf):
        b = self.read(len(buf)); buf[:len(b)] = b; return len(b)

    def seek(self, pos, whence=0):
        self.pos = pos if whence == 0 else (self.pos + pos if whence == 1 else self.size + pos)
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True


def main():
    ds = json.load(open(sys.argv[1]))
    files = [f["dataFile"] for f in ds["data"]["latestVersion"]["files"]
             if f.get("directoryLabel") == "03_Raw_IR_Data"]
    files.sort(key=lambda f: f["filename"])
    want = set(sys.argv[3:])
    out = open(sys.argv[2], "w", newline="")
    w = csv.writer(out)
    w.writerow(["file", "file_id", "bytes", "dataset", "shape", "dtype", "chunks",
                "compression", "attrs", "http_ranges"])
    for f in files:
        if want and f["filename"] not in want:
            continue
        url = resolve(f["id"])
        rf = RangeFile(url, f["filesize"])
        rows = []
        with h5py.File(rf, "r") as h:
            for name in h.keys():  # flat files: one dataset per file
                o = h[name]
                if isinstance(o, h5py.Dataset):
                    rows.append([name, "x".join(map(str, o.shape)), str(o.dtype),
                                 "x".join(map(str, o.chunks)) if o.chunks else "",
                                 o.compression or "",
                                 json.dumps({k: str(v)[:80] for k, v in o.attrs.items()})])
                else:
                    rows.append([name, "group", "", "", "", ""])
        for r in rows:
            w.writerow([f["filename"], f["id"], f["filesize"]] + r + [rf.requests])
        out.flush()
        print(f["filename"], rows, rf.requests, flush=True)
        time.sleep(0.5)  # stay gentle with rdr.kuleuven.be


if __name__ == "__main__":
    main()
