# VecLite benchmark results

> **Subset validation run.** At least one dataset below uses `--limit` (first N train vectors, brute-force ground truth). These numbers validate the harness; full-size results come from the commands in `bench/README.md`.

## Machine

* CPU: AMD Ryzen 7 5800H with Radeon Graphics (8 cores / 16 threads)
* RAM: 15.9 GiB
* OS: Windows-11-10.0.26300-SP0
* Python 3.14.3, SQLite 3.50.4, NumPy 2.5.5
* Note: the machine was shared with other workloads during measurement.

## Commands

```
python bench/datasets.py download sift glove
python bench/datasets.py verify sift glove
python bench/run.py --datasets sift,glove --limit 100000 --runs 5
python bench/filtered.py --datasets sift,glove --limit 100000 --runs 5 --reuse
python bench/report.py --only sift-n100000,glove-n100000
```

## GLOVE (n = 100,000, cosine, 1000 queries, k = 10)

Ground truth: numpy brute force over first 100000 vectors.

![glove-n100000](glove-n100000.png)

Vector chart: [glove-n100000.svg](glove-n100000.svg)

QPS = best single-thread QPS among sweep points reaching the recall target (sweep value in parentheses: ef, or nprobe for IVF-PQ).

| Engine / config | QPS @ R≥0.90 | QPS @ R≥0.95 | QPS @ R≥0.99 | CPU-time QPS @ R≥0.95 | Max recall | Build (s) | On-disk (MB) | Query RSS (MB) | Peak build RSS (MB) | Open + 1st query (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | 3,824 (128) | 2,045 (256) | – | 2,065 | 0.9850 | 6.3 | 58 | 145 | 185 | 135 |
| VecLite HNSW, autocommit per query | 2,673 (128) | 1,642 (256) | – | 1,641 | 0.9850 | (same index) | 58 | 145 | – | 146 |
| VecLite HNSW + SQ8 (rerank 4) | 4,490 (128) | 2,308 (256) | – | 2,286 | 0.9850 | 5.6 | 69 | 127 | 155 | 157 |
| VecLite HNSW + PQ (rerank 4) | – | – | – | – | 0.8943 | 18.3 | 60 | 110 | 174 | 136 |
| sqlite-vec vec0 (exact) | 24 (exact) | 24 (exact) | 24 (exact) | 24 | 1.0000 | 0.9 | 42 | 15 | 70 | 56 |
| hnswlib (in-memory) | 3,985 (128) | 2,161 (256) | – | 2,207 | 0.9848 | 7.0 | 57 | 91 | 104 | 238 |
| faiss HNSWFlat (in-memory) | 3,544 (128) | 1,811 (256) | – | 1,829 | 0.9850 | 7.6 | 56 | 80 | 111 | 29 |
| faiss IVF-PQ + refine (in-memory) | 2,526 (128) | – | – | – | 0.9309 | 15.1 | 45 | 69 | 258 | 26 |

Latency at the cheapest point reaching recall ≥ 0.95:

| Engine / config | param at R≥0.95 | recall | mean (ms) | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | ef=256 | 0.9607 | 0.487 | 0.482 | 0.859 |
| VecLite HNSW, autocommit per query | ef=256 | 0.9607 | 0.605 | 0.598 | 1.009 |
| VecLite HNSW + SQ8 (rerank 4) | ef=256 | 0.9587 | 0.431 | 0.418 | 0.713 |
| sqlite-vec vec0 (exact) | exact | 1.0000 | 42.507 | 41.391 | 55.667 |
| hnswlib (in-memory) | ef=256 | 0.9603 | 0.460 | 0.463 | 0.761 |
| faiss HNSWFlat (in-memory) | ef=256 | 0.9616 | 0.550 | 0.549 | 0.830 |

Library versions: `veclite-none` 0.1.0 avx2 (Python 3.14.3); `veclite-none-autocommit` 0.1.0 avx2 (Python 3.14.3); `veclite-sq8` 0.1.0 avx2 (Python 3.14.3); `veclite-pq` 0.1.0 avx2 (Python 3.14.3); `sqlite-vec` v0.1.9 (Python 3.14.3); `hnswlib` 0.8.0 (Python 3.12.16); `faiss-hnsw` 1.16.0 (Python 3.14.3); `faiss-ivfpq` 1.16.0 (Python 3.14.3)

## SIFT (n = 100,000, l2, 1000 queries, k = 10)

Ground truth: numpy brute force over first 100000 vectors.

![sift-n100000](sift-n100000.png)

Vector chart: [sift-n100000.svg](sift-n100000.svg)

QPS = best single-thread QPS among sweep points reaching the recall target (sweep value in parentheses: ef, or nprobe for IVF-PQ).

| Engine / config | QPS @ R≥0.90 | QPS @ R≥0.95 | QPS @ R≥0.99 | CPU-time QPS @ R≥0.95 | Max recall | Build (s) | On-disk (MB) | Query RSS (MB) | Peak build RSS (MB) | Open + 1st query (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | 17,718 (24) | 11,262 (48) | 6,563 (96) | 10,667 | 1.0000 | 4.7 | 69 | 169 | 224 | 152 |
| VecLite HNSW, autocommit per query | 3,603 (96) | 3,603 (96) | 3,603 (96) | 3,556 | 1.0000 | (same index) | 69 | 169 | – | 314 |
| VecLite HNSW + SQ8 (rerank 4) | 9,827 (32) | 9,827 (32) | 8,054 (64) | 9,143 | 1.0000 | 3.6 | 83 | 146 | 185 | 175 |
| VecLite HNSW + PQ (rerank 4) | 8,253 (16) | 8,253 (16) | 4,292 (192) | 8,000 | 0.9922 | 14.7 | 72 | 125 | 209 | 148 |
| sqlite-vec vec0 (exact) | 20 (exact) | 20 (exact) | 20 (exact) | 20 | 1.0000 | 1.1 | 54 | 15 | 85 | 58 |
| hnswlib (in-memory) | 14,448 (24) | 12,198 (32) | 5,573 (96) | 10,667 | 1.0000 | 5.4 | 68 | 102 | 117 | 250 |
| faiss HNSWFlat (in-memory) | 14,287 (24) | 11,701 (32) | 4,868 (96) | 12,800 | 1.0000 | 7.0 | 67 | 91 | 125 | 32 |
| faiss IVF-PQ + refine (in-memory) | 4,093 (32) | 4,093 (32) | 1,432 (128) | 4,000 | 0.9955 | 20.5 | 57 | 115 | 288 | 69 |

Latency at the cheapest point reaching recall ≥ 0.95:

| Engine / config | param at R≥0.95 | recall | mean (ms) | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | ef=48 | 0.9768 | 0.087 | 0.087 | 0.131 |
| VecLite HNSW, autocommit per query | ef=96 | 0.9957 | 0.274 | 0.269 | 0.434 |
| VecLite HNSW + SQ8 (rerank 4) | ef=32 | 0.9677 | 0.100 | 0.099 | 0.172 |
| VecLite HNSW + PQ (rerank 4) | ef=16 | 0.9620 | 0.120 | 0.118 | 0.182 |
| sqlite-vec vec0 (exact) | exact | 1.0000 | 50.295 | 48.939 | 65.073 |
| hnswlib (in-memory) | ef=32 | 0.9536 | 0.080 | 0.080 | 0.132 |
| faiss HNSWFlat (in-memory) | ef=32 | 0.9541 | 0.084 | 0.084 | 0.133 |
| faiss IVF-PQ + refine (in-memory) | nprobe=32 | 0.9592 | 0.243 | 0.236 | 0.352 |

Library versions: `veclite-none` 0.1.0 avx2 (Python 3.14.3); `veclite-none-autocommit` 0.1.0 avx2 (Python 3.14.3); `veclite-sq8` 0.1.0 avx2 (Python 3.14.3); `veclite-pq` 0.1.0 avx2 (Python 3.14.3); `sqlite-vec` v0.1.9 (Python 3.14.3); `hnswlib` 0.8.0 (Python 3.12.16); `faiss-hnsw` 1.16.0 (Python 3.14.3); `faiss-ivfpq` 1.16.0 (Python 3.14.3)

## Filtered: GLOVE (n = 100,000, 200 queries, predicate `tag < T, tag = id % 100`)

![glove-n100000-filtered](glove-n100000-filtered.png)

Chart x-axis starts at 0.5 here because filtered graph search can lose recall at low selectivity. `[brute]`/`[graph]` = VecLite planner choice at that point.

| Engine | tag<50: QPS @ R≥0.95 | tag<50: max recall | tag<10: QPS @ R≥0.95 | tag<10: max recall | tag<1: QPS @ R≥0.95 | tag<1: max recall |
|---|---:|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | 167 (192) [graph] | 0.996 | 858 (64) [brute] | 1.000 | 4,234 (24) [brute] | 1.000 |
| sqlite-vec vec0 (exact) | 29 (exact) | 1.000 | 31 (exact) | 1.000 | 32 (exact) | 1.000 |
| hnswlib (in-memory) | 1,154 (192) | 0.996 | 765 (64) | 1.000 | 334 (16) | 1.000 |
| faiss HNSWFlat (in-memory) | 1,164 (384) | 0.978 | 864 (512) | 0.954 | – | 0.815 |

## Filtered: SIFT (n = 100,000, 200 queries, predicate `tag < T, tag = id % 100`)

![sift-n100000-filtered](sift-n100000-filtered.png)

Chart x-axis starts at 0.5 here because filtered graph search can lose recall at low selectivity. `[brute]`/`[graph]` = VecLite planner choice at that point.

| Engine | tag<50: QPS @ R≥0.95 | tag<50: max recall | tag<10: QPS @ R≥0.95 | tag<10: max recall | tag<1: QPS @ R≥0.95 | tag<1: max recall |
|---|---:|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | 186 (24) [graph] | 1.000 | 1,017 (10) [graph] | 1.000 | 3,897 (512) [brute] | 1.000 |
| sqlite-vec vec0 (exact) | 23 (exact) | 1.000 | 25 (exact) | 1.000 | 25 (exact) | 1.000 |
| hnswlib (in-memory) | 6,601 (24) | 1.000 | 4,375 (10) | 1.000 | 679 (10) | 1.000 |
| faiss HNSWFlat (in-memory) | 8,646 (48) | 1.000 | 5,239 (96) | 0.999 | 1,069 (512) | 0.971 |

## Methodology

* **Data.** ann-benchmarks HDF5 files (`sift-128-euclidean`, `glove-100-angular`), sha256 recorded in
  `data/checksums.json` by `bench/datasets.py verify`. `--limit N` uses the first N train vectors; ground truth
  for a subset is recomputed by exact numpy brute force (never taken from the full-dataset file).
  The first `--nq` test vectors (default 1,000) are the queries for every engine.
* **Recall@10** follows ann-benchmarks: a returned id counts if its true distance is within 1e-3 of the 10th
  true neighbour's distance (tie-robust). True distances are recomputed from the raw vectors, so engine-reported
  distances are never trusted. The JSON also stores strict id-overlap recall (`recall_ids`), duplicates,
  and missing results.
* **QPS / latency.** One process per engine, one connection/index, queries issued sequentially from Python, one
  vector per call, single thread (hnswlib `set_num_threads(1)`, faiss `omp_set_num_threads(1)`). Each operating
  point gets an untimed warm-up pass (100 queries), then `--runs` timed passes; the fastest pass is kept
  (ann-benchmarks convention). Per-query latency is wall time around the call including fetching rows.
  Python call overhead (~2 µs for a trivial SQLite statement here) is included for every engine.
* **Build.** Identical HNSW parameters where they exist: M=16, ef_construction=200. Vectors are streamed from
  HDF5 in 20k-row chunks for every engine (no engine gets the whole matrix at once). SQLite engines:
  `executemany` inside one explicit transaction; build time = inserts + `COMMIT` (VecLite builds its graph at
  commit). Build threads = all logical cores for VecLite, hnswlib and faiss; sqlite-vec has no index to build.
* **Memory.** *Query RSS* = process RSS after the sweep minus RSS before opening the index (fresh process that
  only opened/loaded the persisted index). *Peak build RSS* = peak working set during build minus RSS before.
  SQLite engines use `PRAGMA cache_size` = 1 GiB (configurable) and the page cache counts toward their RSS.
* **On-disk size.** SQLite database file(s); for hnswlib/faiss, the serialized index file.
* **Open + 1st query.** Fresh process: open connection / load index file, then one query. VecLite loads its graph
  from the shadow tables lazily on the first query, so this is its cold-start cost.

## What is not apples-to-apples

* **SQL vs in-process library.** VecLite and sqlite-vec are queried through SQLite (statement step, row
  materialisation, Python `sqlite3` bindings); hnswlib and faiss are called directly with a NumPy array. Both
  paths pay Python overhead, but the SQL path does more per query. hnswlib/faiss are reference points, not
  drop-in alternatives (no persistence, transactions or SQL filtering).
* **SQLite transaction mode.** Main SQLite lines run all queries inside one read transaction (`BEGIN` once).
  On this Windows machine an *autocommit* SELECT costs ~90 µs extra (file lock/unlock + change-counter check;
  measured on a plain table with no extension loaded: 96 µs autocommit vs 2 µs in a read transaction). The
  `autocommit per query` line shows VecLite as a naive application would see it.
* **sqlite-vec is exact brute force** (one operating point, recall 1.0). It is the natural "SQLite without an
  ANN index" baseline, not a competing ANN index. The PyPI wheel is used as shipped.
* **Quantized VecLite** re-scores `k * rerank` (= 40) candidates with exact float32 vectors read from the data
  table, so its effective ef is `max(ef, 40)`; sweep points with ef < 40 collapse onto ef = 40.
  faiss IVF-PQ is wrapped in `IndexRefineFlat(k_factor=4)` to be comparable; its sweep knob is nprobe, not ef.
* **faiss HNSW / IVF on angular data** use inner product on L2-normalised vectors (equivalent ranking to cosine).
* **hnswlib runs under a different interpreter** (conda-forge CPython 3.12; no hnswlib wheel for CPython 3.14).
  NumPy/h5py versions match; per-call overhead may differ slightly between interpreter versions.
* **Filtered search.** hnswlib's filter is a Python callable invoked per visited candidate (interpreter
  overhead); faiss uses a C++ `IDSelectorBitmap`; VecLite builds an allow-list from an indexed metadata column
  and chooses between filtered graph search and brute force over the allowed rows (`[plan]` in the filtered
  table, mirrored from the planner in `src/sqlite/vtab.cpp`); sqlite-vec filters inside its exact scan.
* **Shared machine.** Other workloads may have been running; build times (multi-threaded) are the most sensitive.
* **pgvector** is not available locally; it is future work.

## VecLite observations (from the 100k subset validation, 2026-11-25)

Each has a repro in `bench/repro/`. No C++ was changed.

1. **Filtered queries cost O(rows passing the filter).** `run_knn()` (`src/sqlite/vtab.cpp`) rebuilds the
   allow-list on every query (`SELECT id FROM <t>_data WHERE ...`, plus one `index.find()` per row) before
   the graph search. SIFT-100k in a read transaction: unfiltered ef=64 0.10 ms; `tag<50` 4.4-5.5 ms; `tag<10`
   1.1-1.4 ms; `tag<1` 0.26-0.28 ms, roughly independent of ef (about 0.1 us per passing row). Expect about
   50-100 ms/query at 1M rows and 50% selectivity, where hnswlib/faiss filter per visited node.
   Repro: `bench/repro/filtered_allowlist_cost.py`.
2. **PQ with the default `rerank=4` hits a recall ceiling, and builds slower.** Only k*4 PQ-ranked candidates
   are re-scored, so on GloVe-100k recall@10 (strict ids) is 0.869 at ef=512 vs 0.979 for float32, and
   `rerank=16` gives 0.964. PQ builds about 3x slower than float32 / 4x slower than SQ8 (SIFT-100k: 14.7 s vs
   4.7 s / 3.6 s; COMMIT dominates, probably codebook training + encoding). Repro:
   `bench/repro/pq_build_and_plateau.py`.
3. **Quantized ef floor.** The effective ef is `max(ef, k*rerank)` = 40, so SQ8/PQ sweep points below ef=40
   are identical. This is by design; worth documenting in `docs/sql-api.md`.
4. **Cold start.** The first KNN query on a fresh connection loads the graph from the shadow tables: about
   0.13-0.18 s at 100k ("Open + 1st query" column; hnswlib load_index is 0.24 s). Measure at 1M.
5. **SQL layer overhead is negligible.** Back to back on SIFT-100k, `bench_core.exe` (C++ core) gave 27.7k /
   15.8k / 5.4k QPS at ef=10/32/128, and VecLite through Python `sqlite3` gave 30.6k / 16.3k / 5.8k QPS.
6. **Not VecLite:** autocommit SELECTs cost about 90 µs each on this Windows machine (see above).
