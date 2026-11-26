# VecLite benchmarks

Recall-vs-QPS comparisons in the style of [ann-benchmarks](https://ann-benchmarks.com), plus a
filtered-search benchmark. Results land in `bench/results/*.json`, and `bench/report.py` turns them into
`docs/benchmarks/RESULTS.md` with charts. Methodology and fairness caveats are written into RESULTS.md.

| File | Purpose |
|---|---|
| `datasets.py` | download / verify ann-benchmarks HDF5, brute-force ground truth for subsets, `.fvecs/.ivecs` export |
| `run.py` | unfiltered benchmark: build + ef sweep for every engine/config |
| `filtered.py` | filtered k-NN (`tag = id % 100`, `tag < 50 / 10 / 1`) with brute-force filtered ground truth |
| `report.py` | JSON to PNG/SVG charts and `docs/benchmarks/RESULTS.md` |
| `worker.py` | one engine, one phase (build or query) per process; spawned by run.py / filtered.py |
| `harness.py` | shared orchestration, recall/latency metrics, machine info |
| `engines/` | one adapter module per engine: `veclite_engine`, `sqlitevec_engine`, `hnswlib_engine`, `faiss_engine` |
| `repro/` | standalone repros for VecLite performance findings (see RESULTS.md) |
| `bench_core.cpp` | C++ core benchmark (no SQLite), built as `build/bench_core.exe` |

Engine configs (`--engines`): `veclite-none`, `veclite-none-autocommit`, `veclite-sq8`, `veclite-pq`,
`sqlite-vec`, `sqlite-vec-autocommit`, `hnswlib`, `faiss-hnsw`, `faiss-ivfpq`.

## Setup (Windows, from the repo root)

```powershell
python -m venv .venv-bench                      # CPython 3.14
.venv-bench\Scripts\python -m pip install numpy h5py matplotlib psutil sqlite-vec faiss-cpu
# hnswlib has no wheel for CPython 3.14 (its sdist needs MSVC), so it runs in a conda-forge env.
# run.py finds .venv-bench-conda\python.exe automatically (override with --alt-python).
C:\Users\Steam\anaconda3\Scripts\conda.exe create -y -p .venv-bench-conda -c conda-forge --override-channels `
    python=3.12 hnswlib numpy h5py psutil
```

The VecLite extension is loaded from `build\veclite.dll` (set `VECLITE_EXT` to point elsewhere, without
the extension suffix).

## Data

```powershell
.venv-bench\Scripts\python bench\datasets.py download sift glove   # ~1 GB into data\ (gitignored)
.venv-bench\Scripts\python bench\datasets.py verify sift glove     # shapes + sampled GT check + sha256
```

## Full runs (1M SIFT, 1.18M GloVe)

Run these on an otherwise idle machine. Close other heavy applications first: multi-threaded build
times and single-threaded QPS are both sensitive to background load.

```powershell
.venv-bench\Scripts\python bench\run.py --datasets sift,glove --runs 3
.venv-bench\Scripts\python bench\filtered.py --datasets sift,glove --runs 2 --reuse
.venv-bench\Scripts\python bench\report.py --only sift-n1000000,glove-n1183514
```

* Without `--limit`, the published ground truth (`neighbors`/`distances`) is used.
* `--reuse` in `filtered.py` reuses the hnswlib / faiss-hnsw indexes built by `run.py`. VecLite and
  sqlite-vec are rebuilt with a `tag` metadata column (`*-tags` work dirs).
* Builds and databases go to `data\work\<dataset>-n<N>\<config>\`. Expect several GB for the full sets.
* Memory: every engine streams vectors from HDF5 in 20k-row chunks, so loading never materialises the train
  matrix. Peak memory is dominated by the index itself: roughly 0.6-0.8 GB per float32 HNSW at 1M x 128,
  plus up to 1 GiB of SQLite page cache (`--sqlite-cache-mb`).
* sqlite-vec is exact brute force. At 1M it takes about 1 s per query here, so it gets one timed pass
  (`--exact-runs 1`) and at most 20 warm-up queries. Its single pass over 1,000 queries takes about 15-20 min.
* VecLite filtered queries rebuild their allow-list from SQL on every query, so they cost about 0.1 us per
  *passing* row (more on a loaded machine). At 1M rows and 50% selectivity that is roughly 50-100 ms per query,
  which is why the filtered run uses `--runs 2`. Add `--params 10,32,64,128,256` to shorten it.
  See `bench/repro/filtered_allowlist_cost.py`.
* Approximate wall time on this laptop: a few hours for both datasets with all engines.
* `bench/results/<tag>.json` merges results by engine, so you can re-run one engine:
  `bench\run.py --datasets sift --engines veclite-pq`.

## Subset validation (what was run while the machine was shared)

```powershell
.venv-bench\Scripts\python bench\run.py --datasets sift,glove --limit 100000 --runs 3
.venv-bench\Scripts\python bench\filtered.py --datasets sift,glove --limit 100000 --runs 3 --reuse
.venv-bench\Scripts\python bench\report.py --only sift-n100000,glove-n100000
```

With `--limit N`, ground truth is recomputed by numpy brute force over the first N vectors and cached
in `data\gt\`.

## C++ core benchmark on the same data

```powershell
.venv-bench\Scripts\python bench\datasets.py export sift            # data\vecs\sift_{base,query}.fvecs, _groundtruth.ivecs
.venv-bench\Scripts\python bench\datasets.py export glove
build\bench_core.exe --base data\vecs\sift_base.fvecs --query data\vecs\sift_query.fvecs `
    --gt data\vecs\sift_groundtruth.ivecs --metric l2 --M 16 --efc 200 --nq 1000 `
    --ef 10,16,24,32,48,64,96,128,192,256,384,512
build\bench_core.exe --base data\vecs\glove_base.fvecs --query data\vecs\glove_query.fvecs `
    --gt data\vecs\glove_groundtruth.ivecs --metric cosine --M 16 --efc 200 --nq 1000 `
    --ef 10,16,24,32,48,64,96,128,192,256,384,512
```

`export --limit 100000` writes `sift-n100000_*` files with brute-force ground truth instead. Note that
`bench_core` reads the whole base file into memory (about 0.5 GB for SIFT-1M), and it counts recall by strict
id overlap, so its numbers can sit slightly below the harness's tie-tolerant recall.
