"""Engine adapters. Each adapter lives in its own module and is imported lazily so a
worker process only loads the library it benchmarks (keeps RSS numbers clean).

Adapter contract (see base.Engine):
  build(chunks, n)       -> dict   build phase, own process; must persist to self.workdir
  open()                           query phase, fresh process; load the persisted index
  set_param(p)                     ef / nprobe for the next queries (None = exact engine)
  query(q, k)            -> ids    one query, 0-based dataset ids
  query_filtered(q, k, threshold)  same, restricted to ids with (id % 100) < threshold
  size_bytes()           -> int    on-disk footprint of the persisted index / database
"""
from __future__ import annotations

import importlib

# name -> (module, class, constructor kwargs)
CONFIGS = {
    "veclite-none": ("veclite_engine", "VecLite", {"quant": "none"}),
    "veclite-sq8": ("veclite_engine", "VecLite", {"quant": "sq8"}),
    "veclite-pq": ("veclite_engine", "VecLite", {"quant": "pq"}),
    # Same index as veclite-none, but every query is its own autocommit transaction.
    "veclite-none-autocommit": ("veclite_engine", "VecLite", {"quant": "none", "txn": "autocommit"}),
    "sqlite-vec": ("sqlitevec_engine", "SqliteVec", {}),
    "sqlite-vec-autocommit": ("sqlitevec_engine", "SqliteVec", {"txn": "autocommit"}),
    "hnswlib": ("hnswlib_engine", "Hnswlib", {}),
    "faiss-hnsw": ("faiss_engine", "FaissHNSW", {}),
    "faiss-ivfpq": ("faiss_engine", "FaissIVFPQ", {}),
}

# Engines that need a different interpreter (no wheel for the main venv's Python).
NEEDS_ALT_PYTHON = {"hnswlib"}


def make(config: str, **kw):
    mod, cls, defaults = CONFIGS[config]
    m = importlib.import_module(f"engines.{mod}")
    return getattr(m, cls)(**{**defaults, **kw})
