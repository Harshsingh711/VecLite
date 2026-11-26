# VecLite architecture

VecLite adds approximate nearest-neighbor (ANN) search to SQLite as a loadable
extension. This document explains how it is built and why, including the
tradeoffs that were considered and the bugs that shaped the design.

## Goals

1. Vector search that is *part of the database*: one file, one transaction
   model, filters and joins in plain SQL.
2. Fast enough to replace a separate vector service for up to a few million
   vectors on a laptop.
3. Never lose or corrupt data: the vector index must always agree with the rows
   that were committed.

Non-goals: distributed search, GPUs, datasets much larger than RAM (see
"Future work").

## Layers

```mermaid
flowchart TB
  app["Your app / Python / LangChain"] -->|SQL| vtab
  subgraph ext["veclite extension"]
    vtab["SQLite virtual table<br/>xBestIndex · xFilter · xUpdate · xSync"]
    subgraph core["C++ core (no SQLite dependency)"]
      hnsw["HNSW graph"] --> store["VectorStore<br/>float32 · SQ8 · PQ"] --> simd["Distance kernels<br/>AVX2 · NEON · scalar"]
    end
    vtab --> hnsw
  end
  vtab <-->|same transaction| shadow[("Shadow tables<br/>docs_data · docs_graph · docs_meta")]
```

The core (`include/veclite`, `src/core`) knows nothing about SQLite. It exposes
batch insert, tombstone delete, filtered search, and node-level
import/export with dirty tracking. The SQLite layer (`src/sqlite`) maps SQL onto
it. Keeping the core database-agnostic means a Postgres or DuckDB front end
could reuse it unchanged.

## Storage

| Shadow table | Columns | Role |
| --- | --- | --- |
| `<t>_data` | `id INTEGER PRIMARY KEY, vec BLOB, <metadata>` | Source of truth. Every metadata column gets a B-tree index. |
| `<t>_graph` | `node, rid, level, flags, links, vec` | One row per graph node: neighbor lists for every level, plus compressed codes (or the vector of a deleted node). |
| `<t>_meta` | `k, v` | Parameters, entry point, quantizer codebook, generation counter. |

Live float32 vectors are stored once, in `<t>_data`. The graph table stores
only what is needed to rebuild the in-memory graph without touching the data
table: links, and codes when quantization is on. In quantized mode a load reads
only the graph table, so memory holds codes (16–32× smaller), not floats.

The graph is persisted per node rather than as one big blob, so a transaction
that inserts 10 rows rewrites roughly 10 × (1 + 2M) small rows instead of the
whole index.

## Consistency model

The hard part of putting an in-memory index inside a transactional database is
rollbacks: SQLite can undo a statement, a savepoint, or a whole transaction, and
the in-memory graph has to follow.

VecLite's rule: **writes never touch the graph directly.**

1. `xUpdate` (INSERT/UPDATE/DELETE) writes `<t>_data` and appends the row id to
   a `pending` list. That's all.
2. Before a query runs, or at `COMMIT` (`xSync`), pending row ids are applied to
   the in-memory graph. For each touched id: remove its node if present, then
   add the current vector from `<t>_data` if the row still exists. The order of
   operations doesn't matter, so the pending list is just a set of ids.
3. `xSync` writes every dirty graph node and the metadata to the shadow tables
   *inside the committing transaction*, then bumps a generation counter.

This gives the following properties:

- **Bulk loads are fast.** 1M inserts in one transaction just append to `pending`;
  the graph is built once, in parallel, at `COMMIT`.
- **Crash safety comes from SQLite.** Data and graph rows commit atomically. A
  crash before `COMMIT` loses both; a crash after keeps both.
- **Rollback is cheap to get right.** If the in-memory graph has not absorbed
  anything from the transaction, `ROLLBACK` only clears `pending`. If it has,
  the graph is dropped and lazily reloaded from the shadow tables, which SQLite
  has already rolled back.
- **Savepoints are exact.** `xSavepoint` records the length of `pending` and an
  apply epoch. `ROLLBACK TO` truncates `pending`; if the graph absorbed work
  after the savepoint, it is reloaded and the surviving pending ids are replayed.
  The shadow tables never change mid-transaction (they're written only in
  `xSync`), so the reload is always the transaction's starting state.
- **Multiple connections stay in sync.** Each connection caches its own graph.
  Every query compares the cached generation with `<t>_meta.gen` (one indexed
  read) and reloads if another connection committed.
- **Self-healing.** On load, if the graph is malformed (bad link targets, wrong
  entry point, live node without a row) or its live count disagrees with
  `count(*)` on the data table, VecLite rebuilds it from `<t>_data`. The fuzzer
  exercises this path with corrupted graph rows.

## HNSW

The graph follows Malkov & Yashunin (2016): a multi-layer proximity graph with
`M` links per node on upper layers and `2M` on layer 0, built with the
neighbor-selection heuristic, searched greedily from the top layer down.

Implementation notes:

- **Memory layout.** Layer-0 links are a single flat `uint32` array
  (`n × (2M+1)`), so a node's neighbors are one contiguous read. Upper layers
  (≈1/M of nodes) use small per-node arrays. Visited sets are epoch-stamped
  `uint16` arrays reused from a pool, so a search never clears memory.
- **Parallel construction.** Batch inserts run on all cores with striped mutexes
  (16K stripes) guarding neighbor lists.
- **Deletes** are tombstones: deleted nodes still route searches but are never
  returned. When tombstones outnumber live nodes, the graph is rebuilt.

### A concurrency bug and its fix

The first parallel build had recall that plateaued at 0.994 even with
`ef = 1024`, while the single-threaded build reached 1.0. A diagnostic showed 41
of 10,000 nodes with no incoming links (unreachable), and 74 nodes that could
not find *themselves*.

Two causes:

1. **Half-built nodes were visible.** A node was linked into its neighbors' lists
   level by level. Another thread could reach it on an upper layer, descend into
   a layer where its links were still empty, and attach itself to that node
   alone. When the first thread finished, it overwrote that list and dropped
   the newcomer's only incoming link.
2. **Cold start contention.** With a nearly empty graph, 16 threads all compete
   for the same few neighbor lists and prune each other out.

Fixes: inserts are now **two-phase**. Phase 1 writes the new node's own links
on every level while nothing points to it, so no other thread can see it yet.
Phase 2 adds the reverse links that make it reachable. The first 2,048 nodes of
an empty graph are inserted sequentially, and a final pass re-links any node
that still has no incoming edge. After the fix: 0 orphans and 0 self-misses,
with parallel recall matching single-threaded recall.

## Filtered search

`WHERE embedding MATCH ? AND k = 10 AND year >= 2020` is planned by
`xBestIndex`: the metadata constraint is passed into `xFilter`, which runs it
as an indexed SQL query on `<t>_data` and turns the matching row ids into a
bitset over graph nodes. Then one of two strategies runs:

- **Filtered graph search.** Disallowed nodes are still traversed (they keep the
  graph connected) but never enter the result set. The search keeps expanding
  until it has `ef` allowed candidates.
- **Brute force over the allowed set**, when the filter is selective enough that
  scanning it is cheaper.

The planner estimates graph cost as `ef × 2M / selectivity` distance
evaluations and brute-force cost as the number of allowed rows, and picks the
cheaper. This avoids the well-known failure mode of post-filtering (asking for
k results, filtering, and getting back fewer than k) and the cost blow-up of
pure in-graph filtering at 1% selectivity.

## Quantization

| Mode | Bytes per 768-d vector | How distances work |
| --- | --- | --- |
| `none` | 3,072 | float32, SIMD |
| `sq8` | 768 | per-dimension min/max, asymmetric float × uint8 kernel (AVX2/NEON) |
| `pq` | 192 (`pq_m = 192`) | 256-centroid k-means per sub-space, lookup-table distances (ADC) |

Quantizers train automatically once `train_size` vectors exist (sampled up to
65,536). Before that, vectors stay float32. Searches over compressed vectors
fetch `k × rerank` candidates, and the layer re-scores them with exact float32
vectors read from `<t>_data`, so reported distances are always exact.

## SIMD

`simd::active()` picks kernels once, at first use: AVX2+FMA on x86-64 (checked
with CPUID and XGETBV, so the OS must save YMM state), NEON on arm64, scalar
otherwise. Only `simd_avx2.cpp` is compiled with `-mavx2 -mfma`, so the binary
still runs on CPUs without AVX2. `VECLITE_FORCE_SCALAR=1` forces the portable
path for benchmarking and testing. Unit tests check every kernel against the
scalar version for dimensions 1–768, including odd tails.

## Testing

- `test_core`: kernels vs scalar, quantizer round trips, recall vs exact search,
  monotonic recall as `ef` grows, deletes, filtered recall at 1/2, 1/10 and 1/50
  selectivity, persistence round trip, corrupted import rejection.
- `test_sql`: the SQL surface end to end, including transactions, savepoints,
  failing statements mid-transaction, two connections, reload from disk,
  quantized reload, rename, and drop.
- Python suite (`tests/python`), fuzzers (`tests/fuzz`), a crash-consistency
  stress test (`tests/stress`), and CI under ASan, UBSan and TSan.

## Limitations and future work

- Each connection holds its own copy of the graph in memory. A shared-memory
  graph for multi-process readers would cut memory use for servers.
- The whole graph must fit in RAM. A DiskANN-style on-disk layout is the
  natural next step for datasets larger than memory.
- Tombstones are compacted by full rebuild; local repair of neighbor lists
  would make delete-heavy workloads cheaper.
- A Postgres front end over the same core.
