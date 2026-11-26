"""One engine, one phase, one process. Spawned by run.py / filtered.py; not meant to be
called by hand (but it can be, for debugging):

  python bench/worker.py build --config veclite-none --dataset sift --limit 100000 --workdir data/work/x --out b.json
  python bench/worker.py query --config veclite-none --dataset sift --limit 100000 --workdir data/work/x --out q.npz

Build and query run in separate processes so query-phase RSS reflects only the loaded
index (not build-time garbage), and every engine is measured from a cold open.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import psutil  # noqa: E402

import datasets  # noqa: E402
import engines  # noqa: E402


def mem() -> dict:
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None)
    if peak is None:  # POSIX: ru_maxrss is KiB on Linux
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {"rss": mi.rss, "peak_rss": peak}


def make(a):
    spec = datasets.DATASETS[a.dataset]
    return engines.make(a.config, workdir=a.workdir, dim=spec["dim"], metric=spec["metric"],
                        build_threads=a.build_threads, tags=a.tags, sqlite_cache_mb=a.sqlite_cache_mb)


def do_build(a):
    e = make(a)
    n = datasets.n_base(a.dataset, a.limit)
    m0 = mem()
    r = e.build(datasets.iter_train(a.dataset, a.limit), n)
    m1 = mem()
    r.update(n=n, size_bytes=e.size_bytes(), rss_before=m0["rss"], peak_rss_build=m1["peak_rss"],
             describe=e.describe(), pid=os.getpid(), python=sys.version.split()[0])
    Path(a.out).write_text(json.dumps(r, indent=2, default=str))


def timed_pass(fn, qs, k):
    lat = np.empty(len(qs), dtype=np.float64)
    ids = np.full((len(qs), k), -1, dtype=np.int64)
    pc = time.perf_counter_ns
    c0 = time.process_time()
    t0 = pc()
    for i, q in enumerate(qs):
        s = pc()
        r = fn(q, k)
        lat[i] = pc() - s
        n = min(k, len(r))
        ids[i, :n] = r[:n]
    wall = (pc() - t0) / 1e9
    # Process CPU time of the pass (user+kernel, all threads). Queries are single
    # threaded, so this is a contention-robust companion to wall-clock QPS.
    return wall, lat / 1e6, ids, time.process_time() - c0


def do_query(a):
    m0 = mem()
    qs = datasets.queries(a.dataset, a.nq)
    e = make(a)
    t0 = time.perf_counter()
    e.open()
    t1 = time.perf_counter()
    params = [None if p == "none" else int(p) for p in a.params.split(",")] if a.params else e.sweep()
    thresholds = [int(t) for t in a.filter.split(",")] if a.filter else [None]
    # First query on a fresh connection/process: includes lazy index load (VecLite
    # reads its graph from the shadow tables on first use).
    if params[0] is not None:
        e.set_param(params[0])
    s = time.perf_counter()
    (e.query(qs[0], a.k) if thresholds[0] is None else e.query_filtered(qs[0], a.k, thresholds[0]))
    first_query_s = time.perf_counter() - s
    m_loaded = mem()
    ids = np.full((len(thresholds), len(params), len(qs), a.k), -1, dtype=np.int64)
    lat = np.zeros((len(thresholds), len(params), len(qs)))
    wall = np.zeros((len(thresholds), len(params)))
    cpu = np.zeros((len(thresholds), len(params)))
    for ti, thr in enumerate(thresholds):
        fn = e.query if thr is None else (lambda q, k, thr=thr: e.query_filtered(q, k, thr))
        for pi, p in enumerate(params):
            if p is not None:
                e.set_param(p)
            timed_pass(fn, qs[: a.warmup], a.k)  # warm-up (results discarded)
            best = None
            for _ in range(a.runs):
                r = timed_pass(fn, qs, a.k)
                if best is None or r[0] < best[0]:
                    best = r
            wall[ti, pi], lat[ti, pi], ids[ti, pi], cpu[ti, pi] = best
            print(f"  [{e.name}] thr={thr} {e.param_name}={p}: {len(qs) / best[0]:.0f} QPS", flush=True)
    m1 = mem()
    meta = {"open_s": t1 - t0, "first_query_s": first_query_s, "rss_before_open": m0["rss"],
            "rss_loaded": m_loaded["rss"], "rss_after": m1["rss"], "peak_rss_query": m1["peak_rss"],
            "param_name": e.param_name, "describe": e.describe(), "python": sys.version.split()[0]}
    e.close()
    np.savez(a.out, params=np.array([-1 if p is None else p for p in params]),
             thresholds=np.array([-1 if t is None else t for t in thresholds]), ids=ids, lat_ms=lat, wall_s=wall, cpu_s=cpu,
             meta=json.dumps(meta, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build", "query"])
    ap.add_argument("--config", required=True, choices=list(engines.CONFIGS))
    ap.add_argument("--dataset", required=True, choices=list(datasets.DATASETS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build-threads", type=int, default=0)
    ap.add_argument("--sqlite-cache-mb", type=int, default=1024)
    ap.add_argument("--tags", action="store_true")
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--params", default="")
    ap.add_argument("--filter", default="")
    a = ap.parse_args()
    (do_build if a.phase == "build" else do_query)(a)


if __name__ == "__main__":
    main()
