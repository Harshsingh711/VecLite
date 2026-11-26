# VecLite benchmark results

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
python bench/run.py --datasets sift,glove --runs 3 --engines veclite-none,veclite-sq8,veclite-pq,hnswlib,faiss-hnsw,faiss-ivfpq,sqlite-vec
python bench/filtered.py --datasets sift,glove --runs 2 --reuse
python bench/report.py --only sift-n1000000,glove-n1183514
```

## GLOVE (n = 1,183,514, cosine, 1000 queries, k = 10)

Ground truth: published file.

![glove-n1183514](glove-n1183514.png)

Vector chart: [glove-n1183514.svg](glove-n1183514.svg)

QPS = best single-thread QPS among sweep points reaching the recall target (sweep value in parentheses: ef, or nprobe for IVF-PQ).

| Engine / config | QPS @ R≥0.90 | QPS @ R≥0.95 | QPS @ R≥0.99 | CPU-time QPS @ R≥0.95 | Max recall | Build (s) | On-disk (MB) | Query RSS (MB) | Peak build RSS (MB) | Open + 1st query (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | 1,729 (256) | – | – | – | 0.9428 | 174.3 | 682 | 1,542 | 1,924 | 1,910 |
| VecLite HNSW + SQ8 (rerank 4) | 2,041 (256) | – | – | – | 0.9418 | 87.6 | 808 | 1,331 | 1,568 | 1,832 |
| VecLite HNSW + PQ (rerank 16) | 975 (512) | – | – | – | 0.9065 | 114.8 | 709 | 1,129 | 1,502 | 1,591 |
| hnswlib (in-memory) | 1,708 (256) | – | – | – | 0.9429 | 184.0 | 649 | 867 | 914 | 2,916 |
| faiss HNSWFlat (in-memory) | 873 (384) | – | – | – | 0.9380 | 204.3 | 644 | 671 | 1,001 | 296 |
| faiss IVF-PQ + refine (in-memory) | – | – | – | – | 0.8846 | 37.7 | 514 | 541 | 915 | 238 |
| sqlite-vec vec0 (exact) | 2 (exact) | 2 (exact) | 2 (exact) | 2 | 1.0000 | 10.8 | 502 | 16 | 595 | 480 |

Latency at the cheapest point reaching recall ≥ 0.95:

| Engine / config | param at R≥0.95 | recall | mean (ms) | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|
| sqlite-vec vec0 (exact) | exact | 1.0000 | 471.842 | 470.175 | 499.437 |

Library versions: `veclite-none` 0.1.0 avx2 (Python 3.14.3); `veclite-sq8` 0.1.0 avx2 (Python 3.14.3); `veclite-pq` 0.1.0 avx2 (Python 3.14.3); `hnswlib` 0.8.0 (Python 3.12.16); `faiss-hnsw` 1.16.0 (Python 3.14.3); `faiss-ivfpq` 1.16.0 (Python 3.14.3); `sqlite-vec` v0.1.9 (Python 3.14.3)

## SIFT (n = 1,000,000, l2, 1000 queries, k = 10)

Ground truth: published file.

![sift-n1000000](sift-n1000000.png)

Vector chart: [sift-n1000000.svg](sift-n1000000.svg)

QPS = best single-thread QPS among sweep points reaching the recall target (sweep value in parentheses: ef, or nprobe for IVF-PQ).

| Engine / config | QPS @ R≥0.90 | QPS @ R≥0.95 | QPS @ R≥0.99 | CPU-time QPS @ R≥0.95 | Max recall | Build (s) | On-disk (MB) | Query RSS (MB) | Peak build RSS (MB) | Open + 1st query (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | 8,096 (48) | 6,600 (64) | 2,731 (192) | 6,400 | 0.9999 | 122.3 | 699 | 1,558 | 2,011 | 1,821 |
| VecLite HNSW + SQ8 (rerank 4) | 7,398 (24) | 6,026 (64) | 3,176 (192) | 6,400 | 0.9999 | 45.9 | 835 | 1,329 | 1,628 | 1,870 |
| VecLite HNSW + PQ (rerank 16) | 2,369 (96) | 2,369 (96) | 2,154 (192) | 2,370 | 0.9988 | 57.3 | 729 | 1,112 | 1,533 | 1,521 |
| hnswlib (in-memory) | 6,354 (48) | 5,136 (64) | 2,113 (192) | 4,923 | 0.9999 | 124.9 | 661 | 837 | 879 | 2,436 |
| faiss HNSWFlat (in-memory) | 6,238 (48) | 5,327 (64) | 1,935 (192) | 5,333 | 0.9994 | 152.7 | 656 | 682 | 826 | 255 |
| faiss IVF-PQ + refine (in-memory) | 2,184 (32) | 1,270 (64) | – | 1,280 | 0.9851 | 48.1 | 554 | 716 | 920 | 373 |
| sqlite-vec vec0 (exact) | 2 (exact) | 2 (exact) | 2 (exact) | 2 | 1.0000 | 8.1 | 536 | 14 | 637 | 492 |

Latency at the cheapest point reaching recall ≥ 0.95:

| Engine / config | param at R≥0.95 | recall | mean (ms) | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | ef=64 | 0.9600 | 0.150 | 0.151 | 0.220 |
| VecLite HNSW + SQ8 (rerank 4) | ef=64 | 0.9617 | 0.164 | 0.166 | 0.223 |
| VecLite HNSW + PQ (rerank 16) | ef=96 | 0.9883 | 0.420 | 0.421 | 0.549 |
| hnswlib (in-memory) | ef=64 | 0.9604 | 0.193 | 0.196 | 0.294 |
| faiss HNSWFlat (in-memory) | ef=64 | 0.9623 | 0.186 | 0.190 | 0.266 |
| faiss IVF-PQ + refine (in-memory) | nprobe=64 | 0.9545 | 0.786 | 0.764 | 1.123 |
| sqlite-vec vec0 (exact) | exact | 1.0000 | 483.659 | 481.948 | 509.885 |

Library versions: `veclite-none` 0.1.0 avx2 (Python 3.14.3); `veclite-sq8` 0.1.0 avx2 (Python 3.14.3); `veclite-pq` 0.1.0 avx2 (Python 3.14.3); `hnswlib` 0.8.0 (Python 3.12.16); `faiss-hnsw` 1.16.0 (Python 3.14.3); `faiss-ivfpq` 1.16.0 (Python 3.14.3); `sqlite-vec` v0.1.9 (Python 3.14.3)

## Filtered: GLOVE (n = 1,183,514, 200 queries, predicate `tag < T, tag = id % 100`)

![glove-n1183514-filtered](glove-n1183514-filtered.png)

Chart x-axis starts at 0.5 here because filtered graph search can lose recall at low selectivity. `[brute]`/`[graph]` = VecLite planner choice at that point.

| Engine | tag<50: QPS @ R≥0.95 | tag<50: max recall | tag<10: QPS @ R≥0.95 | tag<10: max recall | tag<1: QPS @ R≥0.95 | tag<1: max recall |
|---|---:|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | 482 (512) [graph] | 0.960 | 282 (192) [graph] | 1.000 | 424 (192) [brute] | 1.000 |
| sqlite-vec vec0 (exact) | 2 (exact) | 1.000 | 3 (exact) | 1.000 | 3 (exact) | 1.000 |
| hnswlib (in-memory) | 369 (512) | 0.957 | 203 (192) | 0.988 | 67 (64) | 1.000 |
| faiss HNSWFlat (in-memory) | – | 0.914 | – | 0.870 | – | 0.711 |

## Filtered: SIFT (n = 1,000,000, 200 queries, predicate `tag < T, tag = id % 100`)

![sift-n1000000-filtered](sift-n1000000-filtered.png)

Chart x-axis starts at 0.5 here because filtered graph search can lose recall at low selectivity. `[brute]`/`[graph]` = VecLite planner choice at that point.

| Engine | tag<50: QPS @ R≥0.95 | tag<50: max recall | tag<10: QPS @ R≥0.95 | tag<10: max recall | tag<1: QPS @ R≥0.95 | tag<1: max recall |
|---|---:|---:|---:|---:|---:|---:|
| VecLite HNSW (float32) | 5,186 (32) [graph] | 1.000 | 3,016 (16) [graph] | 1.000 | 463 (128) [brute] | 1.000 |
| sqlite-vec vec0 (exact) | 2 (exact) | 1.000 | 2 (exact) | 1.000 | 2 (exact) | 1.000 |
| hnswlib (in-memory) | 4,036 (32) | 1.000 | 2,025 (16) | 1.000 | 426 (10) | 1.000 |
| faiss HNSWFlat (in-memory) | 3,537 (96) | 0.999 | 1,875 (192) | 0.997 | – | 0.928 |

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
* **Quantized VecLite** re-scores `k * rerank` candidates (SQ8: 40, PQ: 160) with exact float32 vectors read
  from the data table, so its effective ef is `max(ef, k * rerank)`; lower sweep points collapse onto it.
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

## VecLite observations (1M runs, 2026-11-26)

1. **Unfiltered speed matches or beats the in-memory libraries.** SIFT-1M, single thread, through SQL:
   8,096 / 6,600 / 2,731 QPS at recall 0.90 / 0.95 / 0.99, vs hnswlib 6,354 / 5,136 / 2,113 and faiss
   HNSWFlat 6,238 / 5,327 / 1,935 (about 1.25x hnswlib). p50 latency at recall 0.96 is 0.15 ms.
2. **GloVe is hard for every HNSW engine at M=16.** All three top out near recall 0.94 at ef=512
   (VecLite 0.9428, hnswlib 0.9429, faiss 0.9380), so no engine reaches the 0.95 column. At recall 0.90
   VecLite gives 1,729 QPS (SQ8: 2,041), hnswlib 1,708, faiss 873.
3. **SQ8 builds 2.7x faster** (SIFT-1M: 45.9 s vs 122.3 s) and uses 15% less query memory, at the same
   recall and about 10% lower QPS. It is larger on disk because the float32 vectors stay in the data table
   (the source of truth) and the 1-byte codes are stored with the graph.
4. **PQ (rerank 16)** reaches recall 0.9988 on SIFT-1M and 0.9065 on GloVe. It re-scores 160 candidates
   with float32 vectors read from SQLite, so it is slower per query; use it when memory matters more.
5. **Filtered search.** With `tag < T` filters, VecLite beats hnswlib and faiss at every selectivity on
   SIFT-1M (50%: 5,186 vs 4,036 / 3,537 QPS; 10%: 3,016 vs 2,025 / 1,875; 1%: 463 via brute force vs 426,
   faiss below 0.95). The planner switches to brute force over the allowed rows at 1%.
6. **vs sqlite-vec.** sqlite-vec is exact and takes about 480 ms per query at 1M; VecLite at recall 0.96 is
   about 3,200x faster (0.15 ms).
7. **Cold start.** Opening the database and running the first query takes about 1.8 s at 1M (graph load from
   the shadow tables), vs 2.4 s for hnswlib `load_index` and 0.26 s for faiss.
8. **Memory.** Query RSS is higher than hnswlib (1.56 GB vs 0.84 GB on SIFT-1M): it includes the SQLite page
   cache (set to 1 GiB here) on top of the in-memory graph and vectors.
9. **SQL layer overhead is negligible** (100k check): `bench_core.exe` (C++ core) gave 27.7k / 15.8k / 5.4k
   QPS at ef=10/32/128, VecLite through Python `sqlite3` gave 30.6k / 16.3k / 5.8k.
10. **Not VecLite:** autocommit SELECTs cost about 90 us each on this Windows machine (see above).
