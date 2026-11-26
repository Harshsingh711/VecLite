"""Filtered k-NN benchmark: synthetic integer metadata `tag = id % 100`, predicate
`tag < T` with T in {50, 10, 1} -> selectivity 50% / 10% / 1%.

  python bench/filtered.py --datasets sift,glove --limit 100000
  python bench/filtered.py --datasets sift                      # full 1M

Engines
  veclite-none : metadata column `tag integer`, query `... AND k = 10 AND ef = ? AND tag < ?`
                 (VecLite turns the predicate into an allow-list and either runs a filtered
                 graph search or brute force over the allowed rows; see `plan` in results).
  sqlite-vec   : vec0 metadata column `tag integer`, `... AND k = 10 AND tag < ?` (exact).
  hnswlib      : knn_query(filter=lambda label: label % 100 < T)  (Python callback per candidate)
  faiss-hnsw   : SearchParametersHNSW(efSearch, sel=IDSelectorBitmap)  (C++ filter)
Ground truth: numpy brute force over the allowed subset (first --filter-nq test queries).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import datasets  # noqa: E402
import harness as H  # noqa: E402
from engines.base import M, TAG_MOD  # noqa: E402

DEFAULT_ENGINES = "veclite-none,sqlite-vec,hnswlib,faiss-hnsw"
THRESHOLDS = [50, 10, 1]


def filtered_gt(ds, limit, nq, thr, k=100):
    n = datasets.n_base(ds, limit)
    cache = datasets.DATA / "gt" / f"{ds}-n{n}-q{nq}-k{k}-tag_lt{thr}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["ids"], z["dist"]
    t = time.perf_counter()
    ids, dist = datasets.brute_force_gt(ds, datasets.queries(ds, nq), limit, k,
                                        mask_fn=lambda g: (g % TAG_MOD) < thr)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids=ids, dist=dist)
    print(f"[gt] {ds} n={n} tag<{thr}: {time.perf_counter() - t:.1f}s")
    return ids, dist


def veclite_plan(n, thr, ef, k):
    """Mirror of the planner in src/sqlite/vtab.cpp (run_knn): brute force when the
    allow-list is no larger than the estimated filtered-graph cost."""
    allowed = (n // TAG_MOD) * thr + min(n % TAG_MOD, thr)
    sel = allowed / n
    graph_cost = max(ef, k) * 2.0 * M / max(sel, 1e-6)
    return "brute" if (n <= 2048 or allowed <= graph_cost) else "graph"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    H.add_common_args(ap)
    ap.add_argument("--engines", default=DEFAULT_ENGINES)
    ap.add_argument("--filter-nq", type=int, default=200)
    ap.add_argument("--thresholds", default=",".join(map(str, THRESHOLDS)))
    ap.add_argument("--params", default="")
    a = ap.parse_args()
    thrs = [int(t) for t in a.thresholds.split(",")]
    command = "python bench/filtered.py " + " ".join(sys.argv[1:])
    for ds in a.datasets.split(","):
        n = datasets.n_base(ds, a.limit)
        out = H.RESULTS / f"{H.tag(ds, a.limit)}-filtered.json"
        res = json.loads(out.read_text()) if out.exists() else {"engines": {}}
        res.update(dataset=ds, n=n, nq=a.filter_nq, k=a.k, metric=datasets.DATASETS[ds]["metric"],
                   predicate="tag < T, tag = id % 100", thresholds=thrs,
                   selectivity={t: ((n // TAG_MOD) * t + min(n % TAG_MOD, t)) / n for t in thrs},
                   machine=H.machine())
        print(f"=== filtered {ds}: n={n} nq={a.filter_nq}")
        q = datasets.queries(ds, a.filter_nq)
        gts = {t: filtered_gt(ds, a.limit, a.filter_nq, t) for t in thrs}
        datasets.train_memmap(ds)
        for cfg in a.engines.split(","):
            tags = cfg.startswith("veclite") or cfg.startswith("sqlite-vec")
            try:
                b = H.build(cfg, ds, a.limit, a, tags=tags)
                r = H.query(cfg, ds, a.limit, a, a.filter_nq, tags=tags, filt=",".join(map(str, thrs)),
                            params=a.params)
            except Exception as ex:
                print(f"!! {cfg} failed: {ex}")
                res["engines"][cfg] = {"error": str(ex)}
                continue
            by_thr = {}
            for ti, thr in enumerate(r["thresholds"].tolist()):
                gt_ids, gt_dist = gts[thr]
                pts = []
                for pi, p in enumerate(r["params"].tolist()):
                    ids = r["ids"][ti, pi]
                    rc = H.recall(ds, q, ids, gt_dist, a.k, allowed=lambda x, thr=thr: (x % TAG_MOD) < thr)
                    pt = {"param": None if p < 0 else p, **rc, "recall_ids": H.recall_ids(ids, gt_ids, a.k),
                          **H.latency_stats(r["lat_ms"][ti, pi], r["wall_s"][ti, pi], r["cpu_s"][ti, pi])}
                    if cfg.startswith("veclite") and p >= 0:
                        pt["plan"] = veclite_plan(n, thr, p, a.k)
                    pts.append(pt)
                    print(f"  {cfg:12s} tag<{thr:<3d} {r['meta']['param_name']}={pt['param']}: "
                          f"recall={pt['recall']:.4f} qps={pt['qps']:.0f} viol={pt['filter_violations']}"
                          + (f" plan={pt['plan']}" if "plan" in pt else ""))
                by_thr[str(thr)] = pts
            res["engines"][cfg] = {"build": b, "query": r["meta"], "param_name": r["meta"]["param_name"],
                                   "by_threshold": by_thr, "command": command,
                                   "measured_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            out.write_text(json.dumps(res, indent=2, default=str))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
