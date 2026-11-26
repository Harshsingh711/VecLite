# VecLite SQL API

## Loading

```sql
.load ./veclite            -- sqlite3 shell (veclite.dll / veclite.so / veclite.dylib)
```

```python
import sqlite3, veclite
db = sqlite3.connect("app.db")
veclite.load(db)
```

The build also produces `sqlite3-veclite`, a SQLite shell with VecLite built in.

## Creating a table

```sql
CREATE VIRTUAL TABLE docs USING veclite(
  embedding float[384],          -- required: exactly one vector column, float[N]
  title text,                    -- optional metadata columns: text, integer, real, blob, any
  year integer,
  metric=cosine,                 -- l2 (default) | cosine | ip
  M=16,                          -- graph degree (2..128)
  ef_construction=200,           -- build-time candidate list size
  ef_search=64,                  -- default query-time candidate list size
  quant=none,                    -- none | sq8 | pq
  pq_m=96,                       -- PQ sub-spaces (must divide the dimension; default dim/4)
  train_size=10000,              -- vectors collected before training a quantizer
  rerank=4,                      -- quantized search re-scores k*rerank candidates exactly
                                 --   (default 4 for sq8, 16 for pq)
  threads=0                      -- build threads (0 = all cores)
);
```

Every metadata column gets an index on the shadow table so filters are fast.

## Writing

```sql
INSERT INTO docs(rowid, embedding, title, year) VALUES (1, '[0.1, 0.2, ...]', 'Intro', 2024);
INSERT INTO docs(embedding, title) VALUES (:blob, 'Uses a float32 little-endian BLOB');
UPDATE docs SET embedding = :new WHERE rowid = 1;
UPDATE docs SET title = 'Only metadata changes; the graph is untouched' WHERE rowid = 1;
DELETE FROM docs WHERE rowid = 1;
INSERT INTO docs(docs) VALUES ('rebuild');   -- rebuild the graph (and retrain quantizers)
```

Vectors are accepted as a float32 BLOB (`dim * 4` bytes) or JSON text. Writes only
touch the data table. The graph catches up lazily, in parallel, before the next
query or at `COMMIT`, so bulk loads inside one transaction are fast.

## Querying

```sql
-- k nearest neighbors
SELECT rowid, title, distance
FROM docs
WHERE embedding MATCH :query AND k = 10;

-- LIMIT works instead of k (ORDER BY distance is free)
SELECT rowid, distance FROM docs WHERE embedding MATCH :query ORDER BY distance LIMIT 10;

-- metadata filters (=, <, <=, >, >=, !=, IN) are applied during the graph search
SELECT rowid, title FROM docs
WHERE embedding MATCH :query AND k = 10 AND year >= 2020 AND title IN ('a', 'b');

-- per-query accuracy/speed tradeoff; ef = 0 means exact brute-force search
SELECT rowid FROM docs WHERE embedding MATCH :query AND k = 10 AND ef = 200;

-- joins: one KNN search per row of q
SELECT q.id, d.rowid, d.distance
FROM queries q JOIN docs d ON d.embedding MATCH q.vec AND d.k = 5;
```

`distance` is the euclidean distance for `l2`, `1 - cosine_similarity` for `cosine`,
and the negative dot product for `ip` (smaller is always closer).

Notes:

- `ef = 0` is exact for every table type. For `sq8`/`pq` it scans the float32 vectors.
- Quantized tables search at least `k * rerank` candidates, so `ef` values below that
  behave the same.
- Filters other than `=, <, <=, >, >=, !=, IN` on metadata columns (`LIKE`, `IS NULL`,
  `OR`, expressions) are applied by SQLite *after* the search and can return fewer
  than `k` rows. Use a supported filter or raise `k`.
- The set of rows matching a filter is cached per predicate and values (16 entries) and
  invalidated by any write, rollback, or commit from another connection.
- The first query on a new connection loads the graph into memory (about 0.3 s per
  100K 384-d vectors from a warm OS cache); later queries take well under 1 ms.
- `INSERT OR REPLACE`, `INSERT OR IGNORE` and `UPDATE OR REPLACE` behave as they
  do on ordinary tables.

## Functions

| Function | Result |
| --- | --- |
| `veclite_version()` | Library version |
| `veclite_simd()` | Active distance kernels: `avx2`, `neon` or `scalar` |
| `veclite_distance(a, b [, metric])` | Distance between two vectors |
| `veclite_normalize(v)` | Unit-length float32 BLOB |
| `veclite_from_json(text)` | float32 BLOB |
| `veclite_to_json(v)` | JSON array text |
| `veclite_info('docs')` | JSON statistics: rows, node_count, deleted, quantized, ... |

Set `VECLITE_FORCE_SCALAR=1` in the environment to disable SIMD (for benchmarking).

## Storage

All state lives in the database file, in three shadow tables:

| Table | Contents |
| --- | --- |
| `docs_data` | `id`, `vec` (float32 BLOB) and metadata columns. Source of truth. |
| `docs_graph` | One row per graph node: row id, level, flags, neighbor lists, codes |
| `docs_meta` | Parameters, entry point, quantizer codebooks, generation counter |

The graph is written in the same transaction as the data, so a crash never leaves
them out of sync. If the graph is ever missing or inconsistent, VecLite rebuilds
it from `docs_data` automatically.
