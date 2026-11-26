"""sqlite-vec (vec0 virtual table). vec0 KNN is exact brute force -> one operating point.

Build = executemany inside one transaction + COMMIT (same as VecLite).
Query: SELECT rowid FROM t WHERE embedding MATCH ? AND k = ?  [AND tag < ?]
Filtering uses vec0 metadata columns (sqlite-vec >= 0.1.6), evaluated inside the KNN scan.
"""
from __future__ import annotations

import sqlite3
import time

import numpy as np

from .base import TAG_MOD, Engine


def connect(path, cache_mb: int) -> sqlite3.Connection:
    import sqlite_vec

    conn = sqlite3.connect(path, isolation_level=None)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute(f"PRAGMA cache_size = -{cache_mb * 1024}")
    return conn


class SqliteVec(Engine):
    name = "sqlite-vec"
    exact = True

    def __init__(self, txn: str = "read", **kw):
        super().__init__(**kw)
        self.txn = txn
        self.name = "sqlite-vec" + ("-autocommit" if txn == "autocommit" else "")
        self.db = self.workdir / "sqlitevec.db"

    def describe(self):
        d = super().describe()
        d.update(M=None, ef_construction=None, build_threads=1, sqlite_cache_mb=self.sqlite_cache_mb,
                 index="exact brute force (vec0)", query_txn=self.txn)
        return d

    def build(self, chunks, n):
        for suffix in ("", "-journal", "-wal", "-shm"):
            p = self.db.with_name(self.db.name + suffix)
            if p.exists():
                p.unlink()
        conn = connect(self.db, self.sqlite_cache_mb)
        version = conn.execute("SELECT vec_version()").fetchone()[0]
        metric = " distance_metric=cosine" if self.metric == "cosine" else ""
        tag_col = ", tag integer" if self.tags else ""
        conn.execute(f"CREATE VIRTUAL TABLE t USING vec0(embedding float[{self.dim}]{metric}{tag_col})")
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
        conn.close()
        return {"build_s": t2 - t0, "insert_s": t1 - t0, "commit_s": t2 - t1, "version": version}

    def open(self):
        self.conn = connect(self.db, self.sqlite_cache_mb)
        self.sql = "SELECT rowid FROM t WHERE embedding MATCH ? AND k = ?"
        self.sql_f = self.sql + " AND tag < ?"
        if self.txn == "read":
            # One read transaction for the whole query phase. In autocommit mode every
            # SELECT takes and releases the file lock, which costs ~90 us per query on
            # Windows regardless of extension (see docs/benchmarks/RESULTS.md).
            self.conn.execute("BEGIN")
        self.param = None

    def query(self, q, k):
        return np.fromiter((r[0] - 1 for r in self.conn.execute(self.sql, (q.tobytes(), k))), dtype=np.int64)

    def query_filtered(self, q, k, threshold):
        return np.fromiter((r[0] - 1 for r in self.conn.execute(self.sql_f, (q.tobytes(), k, threshold))),
                           dtype=np.int64)

    def size_bytes(self):
        return sum(p.stat().st_size for p in self.workdir.glob("sqlitevec.db*"))

    def close(self):
        if getattr(self, "conn", None):
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")
            self.conn.close()
