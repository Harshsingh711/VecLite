# VecLite RAG demo

Retrieval-augmented generation over ~100k passages, end to end, in **one SQLite file**:

- **Corpus**: all 2,067 unique SQuAD v1.1 dev paragraphs (each has known questions, which gives
  labeled retrieval ground truth) plus 100,000 Simple English Wikipedia passages as distractors
  (articles chunked at sentence boundaries into passages of at most ~250 words, target 150; short
  articles give shorter passages, so the corpus averages 128 words per passage).
- **Indexes in the same file**: a VecLite HNSW table (`embedding float[384], metric=cosine`,
  metadata columns `title`, `source`) and an FTS5 table for BM25, both keyed by the same rowids
  as the plain `passages` table.
- **Search**: vector, BM25, and hybrid (reciprocal rank fusion), with metadata filters pushed
  into the vector search (`AND source = 'squad'`, `AND title = ...`).
- **Answers**: hybrid top-k passages go to Claude, which writes a grounded answer with `[n]`
  citations. Without `ANTHROPIC_API_KEY` the scripts fall back to retrieval-only output.
- **Measured evaluation**: Recall@1/5/10, MRR and latency for every method over all 10,570
  SQuAD dev questions, approximate-vs-exact vector recall with an `ef` sweep, and (if a key is
  set) exact match / token F1 of generated answers. See [RESULTS.md](RESULTS.md).

## Files

| File | Purpose |
| --- | --- |
| `common.py` | Extension loader (`VECLITE_LIB` or `build/veclite`), embedder, vector/BM25/hybrid search |
| `ingest.py` | Build the corpus, embed (batched, resumable), build FTS5 + VecLite indexes, record timings |
| `search.py` | Command-line search in any mode, with `--source` / `--title` filters and `--sql-demo` |
| `ask.py` | Retrieve + generate a cited answer with Claude (retrieval-only without a key) |
| `eval.py` | Retrieval and answer evaluation; writes `RESULTS.md` and `data/rag/eval_results.json` |

## Schema

```sql
CREATE TABLE passages(id INTEGER PRIMARY KEY, title TEXT, source TEXT, text TEXT);
CREATE TABLE questions(qid TEXT PRIMARY KEY, question TEXT, answers TEXT, passage_id INTEGER);
CREATE VIRTUAL TABLE fts_passages USING fts5(title, text, content='passages',
                                             content_rowid='id', tokenize='porter unicode61');
CREATE VIRTUAL TABLE vec_passages USING veclite(embedding float[384], title text, source text,
                                                metric=cosine, M=16, ef_construction=200, ef_search=64);
```

Vectors are embedded into a staging table first (one commit per 1,024 passages, so an
interrupted run resumes where it stopped), then loaded into `vec_passages` in a single
transaction; VecLite builds the HNSW graph in parallel at `COMMIT`.

The three query shapes (run `python search.py --sql-demo`):

```sql
-- vector KNN with a metadata filter applied during the graph search
SELECT rowid, distance FROM vec_passages
WHERE embedding MATCH :query_vec AND k = 10 AND source = 'squad';

-- BM25
SELECT rowid, bm25(fts_passages, 2.0, 1.0) AS score FROM fts_passages
WHERE fts_passages MATCH '"eiffel" OR "tower"' ORDER BY score LIMIT 10;

-- hybrid: reciprocal rank fusion in one statement
WITH v AS (SELECT rowid AS id, row_number() OVER (ORDER BY distance) AS r
           FROM vec_passages WHERE embedding MATCH :query_vec AND k = 50),
     b AS (SELECT rowid AS id, row_number() OVER (ORDER BY bm25(fts_passages)) AS r
           FROM fts_passages WHERE fts_passages MATCH :fts_query
           ORDER BY bm25(fts_passages) LIMIT 50),
     u AS (SELECT id, 1.0 / (60 + r) AS s FROM v UNION ALL SELECT id, 1.0 / (60 + r) FROM b)
SELECT id, sum(s) AS rrf FROM u GROUP BY id ORDER BY rrf DESC LIMIT 10;
```

## Setup

Requirements: the built extension (`build/veclite.dll` / `.so` / `.dylib`, or set `VECLITE_LIB`
to its path without the extension), Python 3.10+ with a `sqlite3` module that has FTS5 and
extension loading enabled (python.org builds do).

```powershell
python -m venv .venv-rag
.venv-rag\Scripts\python -m pip install fastembed pyarrow numpy anthropic
```

Embeddings use [fastembed](https://github.com/qdrant/fastembed) (ONNX Runtime, CPU, no PyTorch,
works on Python 3.14). The default model is `sentence-transformers/all-MiniLM-L6-v2`
(384-d); `--model BAAI/bge-small-en-v1.5` also works (384-d, slower on CPU). Weights are cached
in `data/rag/models/`.

Data (into `data/rag/`, which is gitignored):

```powershell
mkdir data\rag
curl -L -o data\rag\dev-v1.1.json https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json
curl -L -o data\rag\simplewiki-20231101.parquet https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet
```

## Commands

Run from `examples/rag/` with the venv's Python:

```powershell
# 1. Build data/rag/rag.db (SQuAD + 100k distractors). Resumable: rerun after an interruption.
python ingest.py --distractors 100000
#    quick version: python ingest.py --distractors 5000 --db ..\..\data\rag\small.db

# 2. Search
python search.py "Which NFL team represented the AFC at Super Bowl 50?" --mode all --k 3
python search.py "when was it founded" --title "University of Chicago"
python search.py "a famous river" --source simplewiki --mode vector

# 3. Ask (set ANTHROPIC_API_KEY for generated answers; otherwise prints the passages)
python ask.py "Who was the Super Bowl 50 MVP and what did he do?"
python ask.py "How do plants make food?" --source simplewiki --model claude-sonnet-5-5

# 4. Evaluate (all questions; --sample N for a subset) and write RESULTS.md
python eval.py
python eval.py --answer-sample 200              # adds EM / F1 when ANTHROPIC_API_KEY is set
```

`ask.py` and `eval.py` use the Anthropic Python SDK, which reads `ANTHROPIC_API_KEY` from the
environment. The default model is `claude-haiku-5-5`; pass `--model claude-sonnet-5-5` for the
stronger option.

## Results

Full run on 102,067 passages (2,067 SQuAD dev paragraphs + 100,000 Simple English Wikipedia
distractors), all 10,570 SQuAD v1.1 dev questions, `all-MiniLM-L6-v2` embeddings, Ryzen 7 5800H
(shared CPU), single 353 MB SQLite file. Full details, the ef sweep and timings: [RESULTS.md](RESULTS.md).

| Method | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p50 search latency |
|---|---|---|---|---|---|
| Vector (VecLite HNSW, ef=64) | 0.485 | 0.723 | 0.788 | 0.586 | 0.36 ms |
| BM25 (FTS5) | 0.685 | 0.861 | 0.902 | 0.761 | 12.9 ms |
| Hybrid (RRF) | 0.603 | 0.850 | **0.908** | 0.710 | 13.5 ms |

- Ingest: 55.8 min to embed on a shared CPU (30 passages/s); the VecLite index over all
  102,067 vectors builds in **20.5 s** in one transaction. FTS5 builds in 8.6 s.
- HNSW vs exact: at the default `ef=64`, VecLite returns 97.0% of the exact top-10 in 0.21 ms
  versus 8.5 ms for brute force (`ef = 0`); `ef=256` reaches 99.6% in 0.77 ms.
- SQuAD questions were written by people looking at the paragraph, so they share many words with
  it and BM25 wins at rank 1. Hybrid gets the best Recall@10, which is the number that matters
  when the top passages go to an LLM. A small general-purpose embedding model alone loses
  about 11 points of Recall@10 here.
- Cold start: the first KNN query on a new connection loads the HNSW graph from the shadow
  tables, which took 0.5-3 s for 102k nodes on this machine (later queries are sub-millisecond).
  Every `search.py` / `ask.py` invocation pays it once; `eval.py` warms up before timing.
- Answer quality: Claude Haiku 5.5 answering from the hybrid top-5 passages scores **0.635 exact
  match / 0.781 token F1** on 200 random SQuAD questions (0.691 / 0.852 when the gold paragraph was
  retrieved, which happened 90.5% of the time). p50 answer latency 0.58 s.
