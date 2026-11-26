"""Unfiltered recall@k vs QPS benchmark (ann-benchmarks style).

  python bench/run.py --datasets sift,glove --limit 100000          # subset validation
  python bench/run.py --datasets sift                               # full 1M
  python bench/run.py --datasets sift --engines veclite-none,hnswlib --reuse

Every engine/config runs in two fresh worker processes (build, then query) so build
time, on-disk size, and query-phase RSS are measured in isolation. Queries are
single-threaded, sequential, one per call, from Python, warm (untimed warm-up pass
first; fastest of --runs timed passes kept). Results merge into
bench/results/<dataset>-n<N>.json; render with bench/report.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import datasets  # noqa: E402
import engines  # noqa: E402
import harness as H  # noqa: E402

DEFAULT_ENGINES = ("veclite-none,veclite-none-autocommit,veclite-sq8,veclite-pq,sqlite-vec,hnswlib,faiss-hnsw,"
                   "faiss-ivfpq")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    H.add_common_args(ap)
    ap.add_argument("--engines", default=DEFAULT_ENGINES, help=f"comma list from: {', '.join(engines.CONFIGS)}")
    ap.add_argument("--nq", type=int, default=1000, help="first N test queries (same for every engine)")
    ap.add_argument("--params", default="", help="override sweep, e.g. 10,64,256 (applies to all engines)")
    a = ap.parse_args()
    H.RESULTS.mkdir(parents=True, exist_ok=True)
    command = "python bench/run.py " + " ".join(sys.argv[1:])

    for ds in a.datasets.split(","):
        n = datasets.n_base(ds, a.limit)
        out = H.RESULTS / f"{H.tag(ds, a.limit)}.json"
        res = json.loads(out.read_text()) if out.exists() else {"engines": {}}
        res.update(dataset=ds, n=n, nq=a.nq, k=a.k, metric=datasets.DATASETS[ds]["metric"],
                   ground_truth="published file" if n == datasets.DATASETS[ds]["n_train"]
                   else f"numpy brute force over first {n} vectors",
                   machine=H.machine())
        print(f"=== {ds}: n={n} nq={a.nq} k={a.k}")
        gt_ids, gt_dist = datasets.ground_truth(ds, a.limit, a.nq, 100)
        q = datasets.queries(ds, a.nq)
        datasets.train_memmap(ds)  # create evaluator cache up front (not during timing)
        for cfg in a.engines.split(","):
            try:
                b = H.build(cfg, ds, a.limit, a)
                r = H.query(cfg, ds, a.limit, a, a.nq, params=a.params)
            except Exception as ex:  # keep going; record the failure
                print(f"!! {cfg} failed: {ex}")
                res["engines"][cfg] = {"error": str(ex)}
                continue
            pts = []
            for pi, p in enumerate(r["params"].tolist()):
                ids = r["ids"][0, pi]
                rc = H.recall(ds, q, ids, gt_dist, a.k)
                pt = {"param": None if p < 0 else p, **rc, "recall_ids": H.recall_ids(ids, gt_ids, a.k),
                      **H.latency_stats(r["lat_ms"][0, pi], r["wall_s"][0, pi], r["cpu_s"][0, pi])}
                pts.append(pt)
                print(f"  {cfg:12s} {r['meta']['param_name']}={pt['param']}: recall={pt['recall']:.4f} "
                      f"qps={pt['qps']:.0f} cpu_qps={pt['cpu_qps']:.0f} p50={pt['lat_p50_ms']:.3f}ms p99={pt['lat_p99_ms']:.3f}ms")
            res["engines"][cfg] = {"build": b, "query": r["meta"], "param_name": r["meta"]["param_name"],
                                   "points": pts, "command": command,
                                   "measured_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            out.write_text(json.dumps(res, indent=2, default=str))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
