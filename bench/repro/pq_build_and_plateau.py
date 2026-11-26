"""Repro for two VecLite PQ observations from the 100k subset benchmark:

1. Build: quant=pq COMMIT takes ~3x longer than quant=none / sq8 on the same data.
2. Recall plateau: with the default rerank=4, recall@10 stops improving as ef grows
   (SIFT-100k ~0.992, GloVe-100k ~0.89 at ef=512, vs 1.000 / 0.985 for quant=none),
   because only k*rerank = 40 PQ-ranked candidates are re-scored exactly. Raising
   rerank should lift the plateau; this script sweeps rerank to show it.

  .venv-bench\\Scripts\\python bench\\repro\\pq_build_and_plateau.py --dataset glove --limit 100000
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

import datasets  # noqa: E402
from engines.veclite_engine import EXT  # noqa: E402


def build(db, dim, metric, quant, rerank, limit, ds):
    c = sqlite3.connect(db, isolation_level=None)
    c.enable_load_extension(True)
    c.load_extension(EXT)
    c.execute(f"CREATE VIRTUAL TABLE t USING veclite(embedding float[{dim}], metric={metric}, M=16, "
              f"ef_construction=200, quant={quant}, rerank={rerank})")
    t0 = time.perf_counter()
    c.execute("BEGIN")
    for s, x in datasets.iter_train(ds, limit):
        c.executemany("INSERT INTO t(rowid, embedding) VALUES (?, ?)",
                      ((s + i + 1, x[i].tobytes()) for i in range(len(x))))
    t1 = time.perf_counter()
    c.execute("COMMIT")
    t2 = time.perf_counter()
    return c, t1 - t0, t2 - t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="glove")
    ap.add_argument("--limit", type=int, default=100000)
    ap.add_argument("--nq", type=int, default=200)
    a = ap.parse_args()
    spec = datasets.DATASETS[a.dataset]
    gt, _ = datasets.ground_truth(a.dataset, a.limit, 1000, 100)
    q = datasets.queries(a.dataset, a.nq)
    tmp = Path(tempfile.mkdtemp(prefix="veclite-repro-"))
    for quant, rerank in (("none", 4), ("sq8", 4), ("pq", 4), ("pq", 16)):
        c, ins, com = build(str(tmp / f"{quant}{rerank}.db"), spec["dim"], spec["metric"], quant, rerank,
                            a.limit, a.dataset)
        line = f"quant={quant:4s} rerank={rerank:<3d} insert {ins:5.1f}s  commit {com:6.1f}s |"
        for ef in (64, 256, 512):
            c.execute("BEGIN")
            hits = 0
            for i in range(a.nq):
                ids = [r[0] - 1 for r in c.execute(
                    "SELECT rowid FROM t WHERE embedding MATCH ? AND k = 10 AND ef = ?", (q[i].tobytes(), ef))]
                hits += len(set(ids) & set(gt[i, :10].tolist()))
            c.execute("ROLLBACK")
            line += f" ef={ef}: recall_ids={hits / (10 * a.nq):.4f}"
        print(line, flush=True)
        c.close()
    print(f"(databases left in {tmp})")


if __name__ == "__main__":
    main()
