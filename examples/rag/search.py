"""Search the RAG corpus: vector (VecLite HNSW), BM25 (FTS5), or hybrid (reciprocal rank fusion).

Examples:
  python search.py "who designed the Eiffel Tower"
  python search.py "who designed the Eiffel Tower" --mode all --k 3
  python search.py "largest city in the state" --source squad          # metadata filter
  python search.py "when was it founded" --title "University of Chicago" --mode vector
  python search.py --sql-demo                                            # print the raw SQL used
"""
from __future__ import annotations

import argparse
import textwrap

import common
from common import Embedder, Timer


def show(conn, title, hits, width):
    rows = common.fetch_passages(conn, [h[0] for h in hits])
    print(f"\n=== {title} ===")
    for rank, (rid, score) in enumerate(hits, start=1):
        _, ptitle, source, text = rows[rid]
        snippet = textwrap.shorten(text, width=width, placeholder=" ...")
        print(f"{rank:>2}. [{rid}] {ptitle} ({source})  score={score:.4f}\n    {snippet}")


SQL_DEMO = """\
-- 1. vector KNN (VecLite); filters on metadata columns run inside the graph search
SELECT rowid, distance FROM vec_passages
WHERE embedding MATCH :query_vec AND k = 10 AND source = 'squad';

-- 2. BM25 keyword search (FTS5, same rowids as passages / vec_passages)
SELECT rowid, bm25(fts_passages, 2.0, 1.0) AS score FROM fts_passages
WHERE fts_passages MATCH '"eiffel" OR "tower" OR "designed"' ORDER BY score LIMIT 10;

-- 3. hybrid: reciprocal rank fusion of both lists, entirely in SQL
WITH v AS (SELECT rowid AS id, row_number() OVER (ORDER BY distance) AS r
           FROM vec_passages WHERE embedding MATCH :query_vec AND k = 50),
     b AS (SELECT rowid AS id, row_number() OVER (ORDER BY bm25(fts_passages)) AS r
           FROM fts_passages WHERE fts_passages MATCH :fts_query
           ORDER BY bm25(fts_passages) LIMIT 50),
     u AS (SELECT id, 1.0 / (60 + r) AS s FROM v UNION ALL SELECT id, 1.0 / (60 + r) FROM b)
SELECT p.id, p.title, sum(u.s) AS rrf FROM u JOIN passages p ON p.id = u.id
GROUP BY p.id ORDER BY rrf DESC LIMIT 10;"""


def hybrid_sql(conn, text, qvec, k, depth=50):
    """The same RRF as common.hybrid_search, done as a single SQL statement."""
    sql = """
    WITH v AS (SELECT rowid AS id, row_number() OVER (ORDER BY distance) AS r
               FROM vec_passages WHERE embedding MATCH :q AND k = :depth AND ef = :ef),
         b AS (SELECT rowid AS id, row_number() OVER (ORDER BY bm25(fts_passages, 2.0, 1.0)) AS r
               FROM fts_passages WHERE fts_passages MATCH :fts
               ORDER BY bm25(fts_passages, 2.0, 1.0) LIMIT :depth),
         u AS (SELECT id, 1.0 / (60 + r) AS s FROM v UNION ALL SELECT id, 1.0 / (60 + r) FROM b)
    SELECT id, sum(s) AS rrf FROM u GROUP BY id ORDER BY rrf DESC LIMIT :k"""
    return conn.execute(sql, {"q": common.to_blob(qvec), "depth": depth, "ef": max(depth, 64),
                              "fts": common.fts_query(text) or '""', "k": k}).fetchall()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="?")
    ap.add_argument("--db", default=str(common.DEFAULT_DB))
    ap.add_argument("--mode", choices=["vector", "bm25", "hybrid", "hybrid-sql", "all"], default="hybrid")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--ef", type=int, default=None, help="HNSW ef for this query (0 = exact)")
    ap.add_argument("--source", choices=["squad", "simplewiki"], help="filter on the source column")
    ap.add_argument("--title", help="filter on the title column (exact match)")
    ap.add_argument("--width", type=int, default=220)
    ap.add_argument("--sql-demo", action="store_true", help="print the SQL behind each mode and exit")
    args = ap.parse_args()
    if args.sql_demo:
        print(SQL_DEMO)
        return
    if not args.query:
        ap.error("query is required")

    conn = common.connect(args.db)
    model = common.get_meta(conn, "model", common.DEFAULT_MODEL)
    emb = Embedder(model)
    with Timer() as te:
        qvec = emb.embed_queries([args.query])[0]
    print(f"query embedded with {model} in {te.elapsed * 1000:.1f} ms")
    filt = dict(source=args.source, title=args.title)
    modes = ["vector", "bm25", "hybrid"] if args.mode == "all" else [args.mode]
    for mode in modes:
        with Timer() as t:
            if mode == "vector":
                hits = common.vector_search(conn, qvec, args.k, ef=args.ef, **filt)
            elif mode == "bm25":
                hits = common.bm25_search(conn, args.query, args.k, **filt)
            elif mode == "hybrid":
                hits = common.hybrid_search(conn, args.query, qvec, args.k, ef=args.ef, **filt)
            else:
                hits = hybrid_sql(conn, args.query, qvec, args.k)
        label = mode + (f" [source={args.source}]" if args.source else "") + \
            (f" [title={args.title!r}]" if args.title else "")
        show(conn, f"{label}  ({t.elapsed * 1000:.1f} ms)", hits, args.width)


if __name__ == "__main__":
    main()
