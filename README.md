# VecLite

Fast approximate nearest-neighbor search inside SQLite. VecLite is a C++17 SQLite extension that adds
an HNSW vector index as a virtual table, with SIMD distance kernels, SQ8/PQ quantization, metadata
filters in plain SQL, and full transactional consistency. Everything lives in one `.db` file.

```sql
.load ./veclite
CREATE VIRTUAL TABLE docs USING veclite(embedding float[384], title text, year integer, metric=cosine);
INSERT INTO docs(rowid, embedding, title, year) VALUES (1, :vec, 'Intro', 2024);

SELECT rowid, title, distance
FROM docs
WHERE embedding MATCH :query AND k = 10 AND year >= 2020;
```

## Results

SIFT-1M (1,000,000 x 128-d, L2), single thread, recall@10, queried through SQL from Python.
Full tables, charts and methodology: [docs/benchmarks/RESULTS.md](docs/benchmarks/RESULTS.md).

| Engine | QPS @ recall 0.90 | @ 0.95 | @ 0.99 | p50 @ 0.96 |
|---|---:|---:|---:|---:|
| **VecLite HNSW** (through SQLite) | **8,096** | **6,600** | **2,731** | **0.15 ms** |
| hnswlib 0.8 (in-memory library) | 6,354 | 5,136 | 2,113 | 0.20 ms |
| faiss HNSWFlat 1.16 (in-memory library) | 6,238 | 5,327 | 1,935 | 0.19 ms |
| sqlite-vec 0.1.9 (exact scan) | 2 | 2 | 2 | 482 ms |

![SIFT-1M recall vs QPS](docs/benchmarks/sift-n1000000.png)

- **About 1.25x hnswlib** at every recall target, while also persisting to disk, supporting
  transactions and running behind a SQL query planner. The SQL layer costs nearly nothing: the C++ core
  and the Python `sqlite3` path measured within a few percent of each other.
- **About 3,200x faster than sqlite-vec** at recall 0.96 on 1M vectors.
- **Filtered search beats hnswlib and faiss at every selectivity** on SIFT-1M (50% of rows: 5,186 vs
  4,036 / 3,537 QPS; 10%: 3,016 vs 2,025 / 1,875; 1%: 463 vs 426, faiss below recall 0.95). A cost model
  picks graph search or brute force over the allowed rows per query.
- **SQ8 builds 2.7x faster** (46 s vs 122 s for 1M vectors on 16 threads) at the same recall.
- **RAG demo:** on 102K Wikipedia + SQuAD passages, hybrid vector + BM25 search finds the gold passage in
  the top 10 for 90.8% of 10,570 questions, and Claude Haiku answering from the top 5 scores 0.78 F1
  (0.64 exact match) on 200 of them. VecLite returns 97% of the exact top-10 in 0.21 ms vs 8.5 ms
  for exact search. See [examples/rag](examples/rag/RESULTS.md).

Hardware: AMD Ryzen 7 5800H (8C/16T), 16 GB, Windows 11, clang 23, AVX2.

## What's inside

- **HNSW index from scratch** (`src/core/hnsw.cpp`): heuristic neighbor selection, multi-threaded
  construction with striped locks and a two-phase insert, soft deletes, and validated (de)serialization.
- **SIMD kernels** for AVX2+FMA, NEON and scalar, chosen at runtime with `cpuid`.
- **Quantization:** SQ8 (4x smaller, asymmetric distance) and product quantization (k-means codebooks,
  ADC lookup tables), each with exact float32 re-ranking.
- **SQLite virtual table** (`src/sqlite/vtab.cpp`): `xBestIndex` pushes `MATCH`, `k`, `LIMIT`, `ef` and
  `=, <, <=, >, >=, !=, IN` filters into the index. INSERT / UPDATE / DELETE, `OR REPLACE` / `OR IGNORE`,
  savepoints and rollback all keep the graph consistent with the data. State lives in shadow tables, so
  a crash never leaves the index out of sync. If the index is corrupt, VecLite rebuilds it from the data.
- **Python package** (`pip install .`) with a LangChain `VectorStore`.
- **Testing:** C++ unit and SQL tests, 251 pytest tests, libFuzzer targets for the SQL surface and the
  graph deserializer, a crash-consistency stress test that kills the process mid-transaction, ASan/UBSan,
  and CI on Linux, macOS (NEON) and Windows (MSVC). Fuzzing and stress testing found 8 bugs; each now has
  a regression test.

How it works, including the parallel-build race that capped recall at 0.994 and how it was fixed:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Full SQL reference: [docs/sql-api.md](docs/sql-api.md).

## Build

Requires CMake 3.20+, Ninja (optional) and a C++17 compiler. SQLite is bundled.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

This produces the loadable extension (`veclite.so` / `.dylib` / `.dll`), a `sqlite3-veclite` shell with
VecLite built in, the tests and `bench_core`.

Python:

```sh
pip install .
python -c "import sqlite3, veclite; db = sqlite3.connect(':memory:'); veclite.load(db); print(db.execute('select veclite_version(), veclite_simd()').fetchone())"
```

## Usage

```python
import sqlite3, numpy as np, veclite

db = sqlite3.connect("app.db")
veclite.load(db)
db.execute("CREATE VIRTUAL TABLE items USING veclite(embedding float[128], category text, quant=sq8)")

with db:  # bulk loads in one transaction; the graph is built in parallel at COMMIT
    db.executemany("INSERT INTO items(rowid, embedding, category) VALUES (?, ?, ?)",
                   ((i, np.random.rand(128).astype(np.float32).tobytes(), "a" if i % 2 else "b")
                    for i in range(100_000)))

q = np.random.rand(128).astype(np.float32).tobytes()
rows = db.execute("""SELECT rowid, distance FROM items
                     WHERE embedding MATCH ? AND k = 5 AND category = 'a'""", (q,)).fetchall()
```

Per-query accuracy: `AND ef = 200` searches harder, and `AND ef = 0` is exact.

## Reproducing the benchmarks

```sh
python bench/datasets.py download sift glove
python bench/run.py --datasets sift,glove --runs 3
python bench/filtered.py --datasets sift,glove --runs 2 --reuse
python bench/report.py
```

See [bench/README.md](bench/README.md) for engine setup and the fairness notes.

## Layout

```
include/veclite/   core headers (HNSW, quantizers, SIMD, vector store)
src/core/          index, kernels, quantization
src/sqlite/        virtual table, SQL functions, extension entry point
python/veclite/    Python package and LangChain integration
tests/             C++ tests, pytest suite, fuzzers, crash stress test
bench/             benchmark harness (VecLite, hnswlib, faiss, sqlite-vec)
examples/rag/      retrieval-augmented generation demo with evaluation
docs/              architecture, SQL API, benchmark results
```

## License

MIT. See [LICENSE](LICENSE).
