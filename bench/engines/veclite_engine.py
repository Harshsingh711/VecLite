"""VecLite (this repo) via Python's sqlite3 + load_extension.

Build = executemany of float32 BLOBs inside ONE explicit transaction + COMMIT
(VecLite builds the HNSW graph lazily at COMMIT, so both are timed together).
Queries: SELECT rowid FROM t WHERE embedding MATCH ? AND k = ? AND ef = ?
"""
from __future__ import annotations

import os
import sqlite3
import time

import numpy as np

from .base import EF_CONSTRUCTION, M, TAG_MOD, Engine

EXT = os.environ.get("VECLITE_EXT", r"C:\Users\Steam\VSCode\veclite\build\veclite")


def connect(path, cache_mb: int) -> sqlite3.Connection:
    conn = sqlite3.connect(path, isolation_level=None)
    conn.enable_load_extension(True)
    conn.load_extension(EXT)
    conn.enable_load_extension(False)
    conn.execute(f"PRAGMA cache_size = -{cache_mb * 1024}")
    return conn


class VecLite(Engine):
    def __init__(self, quant: str = "none", txn: str = "read", **kw):
        super().__init__(**kw)
        self.quant = quant
        self.txn = txn
        self.name = f"veclite-{quant}" + ("-autocommit" if txn == "autocommit" else "")
        self.db = self.workdir / "veclite.db"

    def describe(self):
        d = super().describe()
        d.update(quant=self.quant, rerank={"sq8": 4, "pq": 16}.get(self.quant),
                 pq_m=self.dim // 4 if self.quant == "pq" else None, train_size=10000 if self.quant != "none" else None,
                 sqlite_cache_mb=self.sqlite_cache_mb, extension=EXT, query_txn=self.txn)
        return d

    def build(self, chunks, n):
        for suffix in ("", "-journal", "-wal", "-shm"):
            p = self.db.with_name(self.db.name + suffix)
            if p.exists():
                p.unlink()
        conn = connect(self.db, self.sqlite_cache_mb)
        self.version = conn.execute("SELECT veclite_version() || ' ' || veclite_simd()").fetchone()[0]
        metric = "cosine" if self.metric == "cosine" else "l2"
        tag_col = ", tag integer" if self.tags else ""
        conn.execute(
            f"CREATE VIRTUAL TABLE t USING veclite(embedding float[{self.dim}]{tag_col}, metric={metric}, "
            f"M={M}, ef_construction={EF_CONSTRUCTION}, quant={self.quant}, threads={self.build_threads})")
        if self.tags:
            sql = "INSERT INTO t(rowid, embedding, tag) VALUES (?, ?, ?)"
            rows = lambda s, x: ((s + i + 1, x[i].tobytes(), (s + i) % TAG_MOD) for i in range(len(x)))
        else:
            sql = "INSERT INTO t(rowid, embedding) VALUES (?, ?)"
            rows = lambda s, x: ((s + i + 1, x[i].tobytes()) for i in range(len(x)))
        t0 = time.perf_counter()
        conn.execute("BEGIN")
        for s, x in chunks:
            conn.executemany(sql, rows(s, x))
        t1 = time.perf_counter()
        conn.execute("COMMIT")
        t2 = time.perf_counter()
        info = conn.execute("SELECT veclite_info('t')").fetchone()[0]
        conn.close()
        return {"build_s": t2 - t0, "insert_s": t1 - t0, "commit_s": t2 - t1, "version": self.version,
                "info": info}

    def open(self):
        self.conn = connect(self.db, self.sqlite_cache_mb)
        self.sql = "SELECT rowid FROM t WHERE embedding MATCH ? AND k = ? AND ef = ?"
        self.sql_f = self.sql + " AND tag < ?"
        if self.txn == "read":
            # One read transaction for the whole query phase. In autocommit mode every
            # SELECT takes and releases the file lock, which costs ~90 us per query on
            # Windows regardless of extension (see docs/benchmarks/RESULTS.md).
            self.conn.execute("BEGIN")
        self.param = 64

    def query(self, q, k):
        return np.fromiter((r[0] - 1 for r in self.conn.execute(self.sql, (q.tobytes(), k, self.param))),
                           dtype=np.int64)

    def query_filtered(self, q, k, threshold):
        return np.fromiter(
            (r[0] - 1 for r in self.conn.execute(self.sql_f, (q.tobytes(), k, self.param, threshold))),
            dtype=np.int64)

    def size_bytes(self):
        return sum(p.stat().st_size for p in self.workdir.glob("veclite.db*"))

    def close(self):
        if getattr(self, "conn", None):
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            self.conn.close()
