# VecLite RAG demo - results

Generated 2026-11-25 22:47 by `examples/rag/eval.py`. Everything (passages, FTS5 index, VecLite HNSW index, questions) lives in one SQLite file.

## Setup

| | |
|---|---|
| Corpus | 102,067 passages: 2,067 unique SQuAD v1.1 dev paragraphs + 100,000 Simple English Wikipedia (20231101) distractor passages from 56,583 articles; avg 127.9 words/passage |
| Questions | 10,570 SQuAD v1.1 dev questions (all) |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384-d, fastembed / ONNX Runtime, CPU) |
| Vector index | VecLite `metric=cosine, M=16, ef_construction=200`, query ef=64 (k=10), quant=none |
| BM25 | SQLite FTS5, `porter unicode61` tokenizer, bm25(title x2, text x1), query = OR of non-stopword terms |
| Hybrid | reciprocal rank fusion (c=60) of vector top-50 and BM25 top-50 |
| Database | 353 MB single file (`data/rag/rag.db`) |
| Hardware | AMD Ryzen 7 5800H with Radeon Graphics, 16 logical CPUs, 16 GB RAM, Windows 11 (10.0.26300); CPU shared with other workloads during the runs |
| Software | Python 3.14.3, SQLite 3.50.4, VecLite 0.1.0 (avx2) |

## Retrieval quality (gold SQuAD paragraph among the top k)

| Method | Recall@1 | Recall@5 | Recall@10 | MRR@10 | mean ms | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| Vector (VecLite HNSW) | 0.485 | 0.723 | 0.788 | 0.586 | 0.46 | 0.36 | 0.66 |
| BM25 (FTS5) | 0.685 | 0.861 | 0.902 | 0.761 | 18.39 | 12.89 | 48.39 |
| Hybrid (RRF) | 0.603 | 0.850 | 0.908 | 0.710 | 19.07 | 13.46 | 49.83 |

Latency is search only, single-threaded, warm cache; query embedding is separate: 3.4 ms p50 / 4.5 ms p95 per single query (batched: 578 queries/s). Hybrid latency includes both searches at depth 50 plus fusion.

## Approximate vs exact vector search (1,000 random questions)

`ann_recall@10` = overlap of HNSW top-10 with the exact brute-force top-10 (`ef = 0`).

| ef | ann recall@10 | Recall@1 | Recall@10 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| exact (0) | 1.0000 | 0.469 | 0.797 | 0.578 | 8.47 | 11.00 |
| 10 | 0.8029 | 0.418 | 0.702 | 0.516 | 0.09 | 0.15 |
| 16 | 0.8710 | 0.437 | 0.733 | 0.538 | 0.09 | 0.15 |
| 32 | 0.9379 | 0.456 | 0.767 | 0.561 | 0.14 | 0.23 |
| 64 | 0.9704 | 0.460 | 0.781 | 0.568 | 0.21 | 0.34 |
| 128 | 0.9880 | 0.464 | 0.791 | 0.573 | 0.43 | 0.66 |
| 256 | 0.9956 | 0.468 | 0.796 | 0.577 | 0.77 | 1.08 |

## Answer quality

Not run: `ANTHROPIC_API_KEY` was not set in the environment. Set it and rerun `python eval.py --answer-sample 200` to add exact match / token F1 against the SQuAD gold answers.

## Ingest timing

| Step | Time |
|---|---|
| Parse SQuAD + chunk Wikipedia + insert passages | 9.4 s |
| FTS5 index build | 8.6 s |
| Embed 102,067 passages (CPU, shared) | 55.8 min (30.5 passages/s) |
| VecLite index build (102,067 x 384-d, one transaction) | 20.5 s (row insert 3.8 s, graph build at COMMIT 16.7 s) |
| Retrieval eval run (10,570 questions x 3 methods) | 6.7 min |

## Commands

```powershell
python ingest.py --distractors 100000
python eval.py 
```

## Notes

- Ground truth is paragraph-level: a question counts as a hit only if its own SQuAD paragraph is retrieved. Other passages (including Simple Wikipedia ones) can also contain the answer, so these recall numbers are a lower bound on how often a useful passage is retrieved.
- Simple Wikipedia articles whose title equals a SQuAD dev article title were excluded from the distractor set; other topical overlap remains.
- SQuAD questions were written by annotators looking at the paragraph, so they share many words with it; this favors BM25 more than real user queries would.
