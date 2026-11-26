"""hnswlib (in-memory reference). M=16, ef_construction=200, same ef sweep as VecLite.

Build uses add_items(num_threads=build_threads), chunked from HDF5; the index is saved
to disk and reloaded in the query process. Queries: one vector per knn_query call,
set_num_threads(1). Filtered search uses knn_query(filter=callable): the callable is a
Python function invoked per candidate, which adds interpreter overhead (not
apples-to-apples with C-level filters).
"""
from __future__ import annotations

import time

import numpy as np

from .base import EF_CONSTRUCTION, M, TAG_MOD, Engine


class Hnswlib(Engine):
    name = "hnswlib"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.path = self.workdir / "hnswlib.bin"
        self.space = "cosine" if self.metric == "cosine" else "l2"

    def describe(self):
        from importlib.metadata import version

        d = super().describe()
        d.update(version=version("hnswlib"), space=self.space, random_seed=100)
        return d

    def build(self, chunks, n):
        import hnswlib

        idx = hnswlib.Index(space=self.space, dim=self.dim)
        t0 = time.perf_counter()
        idx.init_index(max_elements=n, ef_construction=EF_CONSTRUCTION, M=M, random_seed=100)
        for s, x in chunks:
            idx.add_items(x, np.arange(s, s + len(x)), num_threads=self.build_threads)
        t1 = time.perf_counter()
        idx.save_index(str(self.path))
        return {"build_s": t1 - t0, "save_s": time.perf_counter() - t1}

    def open(self):
        import hnswlib

        self.idx = hnswlib.Index(space=self.space, dim=self.dim)
        self.idx.load_index(str(self.path))
        self.idx.set_num_threads(1)
        self.param = 64

    def set_param(self, p):
        self.param = p
        self.idx.set_ef(p)

    def query(self, q, k):
        labels, _ = self.idx.knn_query(q, k=k, num_threads=1)
        return labels[0].astype(np.int64)

    def query_filtered(self, q, k, threshold):
        try:
            labels, _ = self.idx.knn_query(q, k=k, num_threads=1, filter=lambda label: label % TAG_MOD < threshold)
        except RuntimeError:  # hnswlib raises if fewer than k results pass the filter
            return np.zeros(0, dtype=np.int64)
        return labels[0].astype(np.int64)
