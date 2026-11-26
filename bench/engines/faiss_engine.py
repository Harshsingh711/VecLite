"""faiss (in-memory references).

FaissHNSW  : IndexHNSWFlat, M=16, efConstruction=200, same efSearch sweep.
FaissIVFPQ : IndexIVFPQ (nlist ~ 4*sqrt(n) rounded to a power of 2, m=dim/4, 8 bits)
             wrapped in IndexRefineFlat(k_factor=4) -- exact re-ranking of 4k candidates,
             the same idea as VecLite's quantized rerank=4. Sweep: nprobe.
Angular datasets are L2-normalised and searched with inner product.
Build threads = build_threads (OpenMP); queries run with omp_set_num_threads(1),
one vector per search() call.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .base import EF_CONSTRUCTION, M, NPROBE_SWEEP, TAG_MOD, Engine, normalize


class _Faiss(Engine):
    file = "faiss.index"

    def __init__(self, **kw):
        super().__init__(**kw)
        import faiss

        self.faiss = faiss
        self.path = self.workdir / self.file
        self.fmetric = faiss.METRIC_INNER_PRODUCT if self.metric == "cosine" else faiss.METRIC_L2

    def prep(self, x):
        return normalize(x) if self.metric == "cosine" else np.ascontiguousarray(x, dtype=np.float32)

    def describe(self):
        d = super().describe()
        d.update(version=self.faiss.__version__)
        return d

    def open(self):
        self.faiss.omp_set_num_threads(1)
        self.index = self.faiss.read_index(str(self.path))
        self.param = None

    def query(self, q, k):
        _, ids = self.index.search(self.prep(q[None, :]), k)
        return ids[0].astype(np.int64)


class FaissHNSW(_Faiss):
    name = "faiss-hnsw"
    file = "faiss_hnsw.index"

    def build(self, chunks, n):
        f = self.faiss
        f.omp_set_num_threads(self.build_threads)
        t0 = time.perf_counter()
        idx = f.IndexHNSWFlat(self.dim, M, self.fmetric)
        idx.hnsw.efConstruction = EF_CONSTRUCTION
        for _, x in chunks:
            idx.add(self.prep(x))
        t1 = time.perf_counter()
        f.write_index(idx, str(self.path))
        return {"build_s": t1 - t0, "save_s": time.perf_counter() - t1}

    def open(self):
        super().open()
        self._bitmaps = {}

    def set_param(self, p):
        self.param = p
        self.index.hnsw.efSearch = p

    def query_filtered(self, q, k, threshold):
        f = self.faiss
        if threshold not in self._bitmaps:
            n = self.index.ntotal
            mask = (np.arange(n) % TAG_MOD) < threshold
            bits = np.packbits(mask, bitorder="little")
            self._bitmaps[threshold] = (bits, f.IDSelectorBitmap(n, f.swig_ptr(bits)))
        sel = self._bitmaps[threshold][1]
        params = f.SearchParametersHNSW(efSearch=self.param, sel=sel)
        _, ids = self.index.search(self.prep(q[None, :]), k, params=params)
        return ids[0].astype(np.int64)


class FaissIVFPQ(_Faiss):
    name = "faiss-ivfpq"
    param_name = "nprobe"
    file = "faiss_ivfpq.index"

    def describe(self):
        d = super().describe()
        d.update(M=None, ef_construction=None, index="IVF{nlist},PQ{m}x8 + RefineFlat(k_factor=4)",
                 pq_m=self.dim // 4, refine_k_factor=4)
        return d

    def sweep(self):
        return list(NPROBE_SWEEP)

    def build(self, chunks, n):
        f = self.faiss
        f.omp_set_num_threads(self.build_threads)
        nlist = 2 ** round(math.log2(4 * math.sqrt(n)))
        m = self.dim // 4
        t0 = time.perf_counter()
        quant = f.IndexFlat(self.dim, self.fmetric)
        ivf = f.IndexIVFPQ(quant, self.dim, nlist, m, 8, self.fmetric)
        idx = f.IndexRefineFlat(ivf)
        idx.k_factor = 4
        # Train on the first min(n, 200k) vectors (>= 39*nlist for nlist <= 4096).
        it = iter(chunks)
        buf, got = [], 0
        for s, x in it:
            buf.append(self.prep(x))
            got += len(x)
            if got >= min(n, 200_000):
                break
        train = np.concatenate(buf)
        idx.train(train)
        for x in buf:
            idx.add(x)
        del buf, train
        for _, x in it:
            idx.add(self.prep(x))
        t1 = time.perf_counter()
        f.write_index(idx, str(self.path))
        return {"build_s": t1 - t0, "save_s": time.perf_counter() - t1, "nlist": nlist, "pq_m": m}

    def set_param(self, p):
        self.param = p
        self.faiss.extract_index_ivf(self.index).nprobe = p
