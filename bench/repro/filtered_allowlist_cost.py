"""Repro: VecLite filtered k-NN cost scales with the number of rows that PASS the
filter, not with ef, because run_knn() (src/sqlite/vtab.cpp) materialises the
allow-list on every query with `SELECT id FROM <t>_data WHERE <predicate>` and a
per-row hash lookup into a Bitset, before the graph search starts.

Uses the database built by bench/filtered.py (VecLite with a `tag` metadata column):

  .venv-bench\\Scripts\\python bench\\repro\\filtered_allowlist_cost.py data\\work\\sift-n100000\\veclite-none-tags\\veclite.db
"""
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import datasets  # noqa: E402
from engines.veclite_engine import EXT  # noqa: E402

db = sys.argv[1]
c = sqlite3.connect(db, isolation_level=None)
c.enable_load_extension(True)
c.load_extension(EXT)
c.execute("BEGIN")
q = datasets.queries("sift", 50)


def t(label, sql, args, n=50):
    c.execute(sql, args(0)).fetchall()
    s = time.perf_counter()
    for i in range(n):
        c.execute(sql, args(i)).fetchall()
    print(f"{label:48s} {(time.perf_counter() - s) / n * 1e3:8.2f} ms/query", flush=True)


KNN = "SELECT rowid FROM t WHERE embedding MATCH ? AND k = 10 AND ef = ?"
t("unfiltered ef=64", KNN, lambda i: (q[i].tobytes(), 64))
for thr in (50, 10, 1):
    t(f"plain SQL: SELECT id FROM t_data WHERE tag < {thr}", "SELECT id FROM t_data WHERE tag < ?", lambda i: (thr,))
    for ef in (10, 64):
        t(f"filtered tag < {thr}, ef={ef}", KNN + " AND tag < ?", lambda i: (q[i].tobytes(), ef, thr))
