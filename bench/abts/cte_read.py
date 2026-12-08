"""Read the ABTS FFF infrared dataset out of clio-core (CTE).

`clio-cae abts_omni.yaml` ingested, under the tag prefix "abts":
  abts                                   blob "manifest": one line per object
                                         (path, size, file_id, zip member, tag)
  abts/<path>                            a file stored as bytes (csv, xlsx, dat,
                                         stl, txt, and G-code members of
                                         02_G-code.zip): read_bytes(tag)
  abts/<path>.h5/<dataset>               an HDF5 dataset: read_array(tag) gives a
                                         numpy array; blob "description" holds
                                         "tensor<dtype, dims...>"

Environment: `source ./clio_env.sh` first (clio-core bin/ on PYTHONPATH and
LD_LIBRARY_PATH, CLIO_SERVER_CONF pointing at the runtime config).
"""
import io
import os
import re

import numpy as np

import clio_cte_core_ext as cte

_DTYPES = {"float32": np.float32, "float64": np.float64, "int8": np.int8,
           "int16": np.int16, "int32": np.int32, "int64": np.int64,
           "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32,
           "uint64": np.uint64}
_client = None


def connect():
    """Attach to the running clio-core runtime (once per process)."""
    global _client
    if _client is None:
        if not cte.clio_init(cte.RuntimeMode.kClient, False):
            raise RuntimeError("clio_init failed: is the runtime up?")
        if not cte.initialize_cte(os.environ["CLIO_SERVER_CONF"], cte.PoolQuery.Local()):
            raise RuntimeError("initialize_cte failed")
        _client = cte.get_cte_client()
    return _client


def tags(regex):
    """Tag names matching a full-string regex, e.g. r"abts/01_Documentation/.*"."""
    return connect().TagQuery(regex, 0, cte.PoolQuery.Local())


def _blob(tag, name):
    return tag.GetBlob(name, tag.GetBlobSize(name))


def _chunks(tag):
    names = [b for b in tag.GetContainedBlobs() if b.startswith("chunk_")]
    names.sort(key=lambda b: int(b[6:]))
    return b"".join(_blob(tag, b) for b in names)


def manifest(prefix="abts"):
    """Rows of the manifest: dicts with path, size, file_id, member, tag."""
    connect()
    text = _blob(cte.Tag(prefix), "manifest").decode()
    rows = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        path, size, file_id, member, tag = line.split("\t")
        rows.append(dict(path=path, size=int(size), file_id=int(file_id),
                         member=member, tag=tag))
    return rows


def read_array(tag_name):
    """A dataset ingested by the HDF5 assimilator, as a numpy array."""
    connect()
    t = cte.Tag(tag_name)
    desc = _blob(t, "description").decode()
    m = re.fullmatch(r"tensor<(\w+)((?:, *\d+)*)>", desc.strip())
    if not m:
        raise ValueError(f"{tag_name}: unexpected description {desc!r}")
    dtype = _DTYPES[m.group(1)]
    shape = tuple(int(x) for x in re.findall(r"\d+", m.group(2)))
    if 0 in shape:
        return np.zeros(shape, dtype)
    return np.frombuffer(_chunks(t), dtype=dtype).reshape(shape)


def read_bytes(tag_name):
    """A file ingested as binary (e.g. a CSV), as bytes."""
    connect()
    return _chunks(cte.Tag(tag_name))


def read_csv(tag_name, **kw):
    import pandas as pd
    return pd.read_csv(io.BytesIO(read_bytes(tag_name)), encoding="utf-8-sig", **kw)
