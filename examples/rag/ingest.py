"""Build the RAG corpus database: SQuAD dev paragraphs + Simple English Wikipedia distractors.

One SQLite file holds everything:
  passages      id, title, source ('squad' | 'simplewiki'), text       (plain table)
  questions     SQuAD dev questions with gold answers and gold passage id
  fts_passages  FTS5 (BM25) index over passages(title, text), same rowids
  vec_passages  VecLite HNSW index: embedding float[384], metric=cosine, title, source
  rag_meta      model name, corpus counts, timings

Phases (each is resumable; rerunning skips finished work):
  1. corpus   parse SQuAD + chunk Wikipedia, insert passages/questions, build FTS5
  2. embed    embed passages in batches into a staging table (commit per batch)
  3. index    load all vectors into the VecLite table in one transaction (graph build)

Usage:
  python ingest.py                              # full: SQuAD + 100k distractors
  python ingest.py --distractors 20000 --db data/rag/small.db
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import common
from common import DATA_DIR, DIM, Embedder, Timer, to_blob

SQUAD_PATH = DATA_DIR / "dev-v1.1.json"
WIKI_PATH = DATA_DIR / "simplewiki-20231101.parquet"

DROP_SECTIONS = {"references", "other websites", "related pages", "sources", "notes",
                 "further reading", "external links", "gallery", "bibliography"}
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------- corpus prep
def load_squad(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    passages, questions, seen = [], [], {}
    for art in data:
        title = art["title"].replace("_", " ")
        for para in art["paragraphs"]:
            ctx = para["context"].strip()
            if ctx not in seen:
                seen[ctx] = len(passages)
                passages.append((title, ctx))
            pidx = seen[ctx]
            for qa in para["qas"]:
                golds = [a["text"] for a in qa["answers"]]
                questions.append((qa["id"], qa["question"].strip(), json.dumps(golds), pidx))
    return passages, questions


def clean_article(text: str) -> str:
    keep = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if s.lower().rstrip(":") in DROP_SECTIONS:
            break  # trailing boilerplate sections
        if len(s.split()) <= 4 and not s.endswith((".", "!", "?")):
            continue  # section headings, stray list fragments
        keep.append(s)
    return " ".join(keep)


def chunk_words(text: str, lo: int = 150, hi: int = 250, min_words: int = 40):
    """Split text into ~lo..hi word passages at sentence boundaries."""
    chunks, cur, n = [], [], 0
    for sent in _SENT.split(text):
        w = len(sent.split())
        if w > hi:  # pathological run-on: hard split
            words = sent.split()
            for i in range(0, len(words), hi):
                part = words[i:i + hi]
                if cur:
                    chunks.append(" ".join(cur)); cur, n = [], 0
                chunks.append(" ".join(part))
            continue
        if n + w > hi and n >= lo // 2:
            chunks.append(" ".join(cur)); cur, n = [], 0
        cur.append(sent); n += w
        if n >= lo:
            chunks.append(" ".join(cur)); cur, n = [], 0
    if cur:
        tail = " ".join(cur)
        if chunks and n < min_words and len(chunks[-1].split()) + n <= hi + 50:
            chunks[-1] += " " + tail
        elif n >= min_words:
            chunks.append(tail)
    return [c for c in chunks if len(c.split()) >= min_words]


def wiki_passages(path: Path, limit: int, exclude_titles: set[str], seed: int = 0):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["title", "text"])
    titles = table.column("title").to_pylist()
    texts = table.column("text").to_pylist()
    del table
    order = list(range(len(titles)))
    random.Random(seed).shuffle(order)
    out, articles = [], 0
    for i in order:
        if len(out) >= limit:
            break
        if titles[i].lower() in exclude_titles:
            continue
        chunks = chunk_words(clean_article(texts[i]))
        if not chunks:
            continue
        articles += 1
        for c in chunks:
            out.append((titles[i], c))
            if len(out) >= limit:
                break
    return out, articles, len(titles)


def build_corpus(conn, args) -> None:
    if conn.execute("SELECT count(*) FROM passages").fetchone()[0]:
        log("[corpus] passages already present - skipping (use a new --db to rebuild)")
        return
    t0 = time.perf_counter()
    sq_passages, sq_questions = load_squad(SQUAD_PATH)
    log(f"[corpus] SQuAD dev: {len(sq_passages)} unique paragraphs, {len(sq_questions)} questions")
    exclude = {t.lower() for t, _ in sq_passages}
    wiki, n_articles, n_total = ([], 0, 0)
    if args.distractors > 0:
        wiki, n_articles, n_total = wiki_passages(WIKI_PATH, args.distractors, exclude, args.seed)
        log(f"[corpus] Simple Wikipedia: {len(wiki)} passages from {n_articles} of {n_total} articles "
            f"(articles titled like a SQuAD article excluded)")

    with conn:
        conn.executemany(
            "INSERT INTO passages(id, title, source, text) VALUES (?, ?, 'squad', ?)",
            ((i + 1, t, x) for i, (t, x) in enumerate(sq_passages)),
        )
        base = len(sq_passages) + 1
        conn.executemany(
            "INSERT INTO passages(id, title, source, text) VALUES (?, ?, 'simplewiki', ?)",
            ((base + i, t, x) for i, (t, x) in enumerate(wiki)),
        )
        conn.executemany(
            "INSERT INTO questions(qid, question, answers, passage_id) VALUES (?, ?, ?, ?)",
            ((q, text, golds, pidx + 1) for q, text, golds, pidx in sq_questions),
        )
    t_corpus = time.perf_counter() - t0
    with Timer() as t_fts, conn:
        conn.execute("INSERT INTO fts_passages(fts_passages) VALUES ('rebuild')")
    words = conn.execute(
        "SELECT avg(length(text) - length(replace(text, ' ', '')) + 1) FROM passages").fetchone()[0]
    set_meta(conn, squad_passages=len(sq_passages), wiki_passages=len(wiki),
             wiki_articles=n_articles, questions=len(sq_questions),
             avg_words=round(words, 1), corpus_seconds=round(t_corpus, 1),
             fts_seconds=round(t_fts.elapsed, 1), distractor_seed=args.seed)
    log(f"[corpus] {len(sq_passages) + len(wiki)} passages (avg {words:.0f} words) in {t_corpus:.1f}s; "
        f"FTS5 index built in {t_fts.elapsed:.1f}s")


# ----------------------------------------------------------------------- embed
def embed_all(conn, args) -> None:
    total = conn.execute("SELECT count(*) FROM passages").fetchone()[0]
    done = conn.execute("SELECT count(*) FROM pending_vecs").fetchone()[0]
    indexed = conn.execute("SELECT value FROM rag_meta WHERE key='index_seconds'").fetchone()
    if indexed:
        log("[embed] index already built - nothing to embed")
        return
    if done >= total:
        log(f"[embed] all {total} passages already embedded")
        return
    model = get_or_set_model(conn, args.model)
    log(f"[embed] model {model}: {done}/{total} done, embedding {total - done} passages "
        f"(batch {args.batch}, threads {args.threads or 'all'})")
    emb = Embedder(model, threads=args.threads)
    t0 = time.perf_counter()
    start_done, last_id, last_report = done, 0, 0.0
    while True:
        rows = conn.execute(
            "SELECT p.id, p.title, p.text FROM passages p "
            "WHERE p.id > ? AND NOT EXISTS (SELECT 1 FROM pending_vecs s WHERE s.id = p.id) "
            "ORDER BY p.id LIMIT ?", (last_id, args.chunk)).fetchall()
        if not rows:
            break
        last_id = rows[-1][0]
        vecs = emb.embed_passages([f"{t}. {x}" for _, t, x in rows], batch_size=args.batch)
        with conn:
            conn.executemany("INSERT INTO pending_vecs(id, vec) VALUES (?, ?)",
                             ((r[0], to_blob(v)) for r, v in zip(rows, vecs)))
        done += len(rows)
        el = time.perf_counter() - t0
        rate = (done - start_done) / el
        if el - last_report > 30 or done >= total:
            last_report = el
            eta = (total - done) / rate if rate else 0
            log(f"[embed] {done}/{total} ({100 * done / total:.1f}%)  {rate:.1f} passages/s  "
                f"elapsed {el / 60:.1f} min  eta {eta / 60:.1f} min")
    el = time.perf_counter() - t0
    prev = float(get_meta(conn, "embed_seconds") or 0)
    set_meta(conn, embed_seconds=round(prev + el, 1))
    log(f"[embed] finished this run: {done - start_done} passages in {el / 60:.1f} min")


# ----------------------------------------------------------------------- index
def build_index(conn, args) -> None:
    if get_meta(conn, "index_seconds"):
        log("[index] already built")
        return
    total = conn.execute("SELECT count(*) FROM passages").fetchone()[0]
    done = conn.execute("SELECT count(*) FROM pending_vecs").fetchone()[0]
    if done < total:
        sys.exit(f"[index] only {done}/{total} passages embedded - rerun ingest.py to finish")
    conn.execute("DROP TABLE IF EXISTS vec_passages")
    conn.execute(
        f"""CREATE VIRTUAL TABLE vec_passages USING veclite(
              embedding float[{DIM}], title text, source text,
              metric=cosine, M={args.M}, ef_construction={args.ef_construction}, ef_search=64)""")
    log(f"[index] loading {total} vectors into VecLite (M={args.M}, ef_construction={args.ef_construction}) ...")
    t0 = time.perf_counter()
    conn.execute("BEGIN")
    conn.execute(
        "INSERT INTO vec_passages(rowid, embedding, title, source) "
        "SELECT p.id, s.vec, p.title, p.source FROM passages p JOIN pending_vecs s ON s.id = p.id")
    t_insert = time.perf_counter() - t0
    conn.execute("COMMIT")  # the HNSW graph is built here (parallel, lazily)
    t_total = time.perf_counter() - t0
    info = json.loads(conn.execute("SELECT veclite_info('vec_passages')").fetchone()[0])
    log(f"[index] rows inserted in {t_insert:.1f}s, graph built + committed in {t_total - t_insert:.1f}s "
        f"(total {t_total:.1f}s); info: {info}")
    if info.get("node_count") != total:
        log(f"[index] WARNING: node_count {info.get('node_count')} != {total}")
    set_meta(conn, index_seconds=round(t_total, 1), index_insert_seconds=round(t_insert, 1),
             index_M=args.M, index_ef_construction=args.ef_construction)
    if not args.keep_staging:
        with conn:
            conn.execute("DROP TABLE pending_vecs")
        conn.execute("VACUUM")
        conn.execute("CREATE TABLE IF NOT EXISTS pending_vecs(id INTEGER PRIMARY KEY, vec BLOB)")


# ---------------------------------------------------------------------- helpers
def set_meta(conn, **kv) -> None:
    with conn:
        conn.executemany("INSERT OR REPLACE INTO rag_meta(key, value) VALUES (?, ?)",
                         ((k, str(v)) for k, v in kv.items()))


def get_meta(conn, key):
    return common.get_meta(conn, key)


def get_or_set_model(conn, model):
    stored = get_meta(conn, "model")
    if stored and stored != model:
        sys.exit(f"database was embedded with {stored}; pass --model {stored} or use a new --db")
    set_meta(conn, model=model, dim=DIM)
    return model


SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS passages(
  id INTEGER PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS questions(
  qid TEXT PRIMARY KEY, question TEXT NOT NULL, answers TEXT NOT NULL,
  passage_id INTEGER NOT NULL REFERENCES passages(id));
CREATE VIRTUAL TABLE IF NOT EXISTS fts_passages USING fts5(
  title, text, content='passages', content_rowid='id', tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS pending_vecs(id INTEGER PRIMARY KEY, vec BLOB NOT NULL);
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(common.DEFAULT_DB))
    ap.add_argument("--distractors", type=int, default=100_000,
                    help="number of Simple English Wikipedia distractor passages (default 100000)")
    ap.add_argument("--seed", type=int, default=0, help="article shuffle seed for distractor sampling")
    ap.add_argument("--model", default=common.DEFAULT_MODEL)
    ap.add_argument("--batch", type=int, default=16, help="embedding batch size")
    ap.add_argument("--chunk", type=int, default=1024, help="passages per committed chunk")
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime threads (default all)")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--ef-construction", dest="ef_construction", type=int, default=200)
    ap.add_argument("--keep-staging", action="store_true", help="keep the raw vector staging table")
    ap.add_argument("--phase", choices=["all", "corpus", "embed", "index"], default="all")
    args = ap.parse_args()

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    conn = common.connect(args.db, must_exist=False)
    conn.executescript(SCHEMA)
    t0 = time.perf_counter()
    if args.phase in ("all", "corpus"):
        build_corpus(conn, args)
    if args.phase in ("all", "embed"):
        embed_all(conn, args)
    if args.phase in ("all", "index"):
        build_index(conn, args)
    size = Path(args.db).stat().st_size / 2**20
    log(f"[done] {args.db}: {size:.0f} MB, this run {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
