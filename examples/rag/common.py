"""Shared helpers for the VecLite RAG demo: loading the extension, embedding, search."""
from __future__ import annotations

import os
import re
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data" / "rag"
DEFAULT_DB = DATA_DIR / "rag.db"
MODEL_CACHE = DATA_DIR / "models"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384

# Query instruction recommended by the BGE authors for passage retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# --------------------------------------------------------------------------- db
def load_veclite(conn: sqlite3.Connection) -> None:
    """Load the VecLite extension. Honors VECLITE_LIB, else uses build/veclite."""
    lib = os.environ.get("VECLITE_LIB") or str(REPO / "build" / "veclite")
    conn.enable_load_extension(True)
    try:
        conn.load_extension(lib)
    finally:
        conn.enable_load_extension(False)


def connect(db_path: str | Path = DEFAULT_DB, *, must_exist: bool = True) -> sqlite3.Connection:
    db_path = Path(db_path)
    if must_exist and not db_path.exists():
        sys.exit(f"database {db_path} not found - run ingest.py first")
    conn = sqlite3.connect(str(db_path))
    load_veclite(conn)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-262144")  # 256 MB page cache
    return conn


def get_meta(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    try:
        row = conn.execute("SELECT value FROM rag_meta WHERE key = ?", (key,)).fetchone()
    except sqlite3.OperationalError:
        return default
    return row[0] if row else default


# ------------------------------------------------------------------- embedding
class Embedder:
    """fastembed (ONNX Runtime, CPU) wrapper returning unit-length float32 vectors."""

    def __init__(self, model_name: str = DEFAULT_MODEL, threads: int | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.model = TextEmbedding(model_name, cache_dir=str(MODEL_CACHE), threads=threads)
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def _embed(self, texts: list[str], batch_size: int) -> np.ndarray:
        # Sort by length so each batch pads to a similar length (large CPU win), then unsort.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs = np.asarray(list(self.model.embed([texts[i] for i in order], batch_size=batch_size)),
                          dtype=np.float32)
        out = np.empty_like(vecs)
        out[order] = vecs
        return _normalize(out)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self._embed(texts, batch_size)

    def embed_queries(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self._embed([self.query_prefix + t for t in texts], batch_size)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (v / n).astype(np.float32)


def to_blob(vec: np.ndarray) -> bytes:
    """float32 little-endian BLOB, the native VecLite vector format."""
    return np.asarray(vec, dtype="<f4").tobytes()


# ---------------------------------------------------------------------- search
_STOP = set(
    """a an and are as at be by for from has have he her his how i in is it its of on or
    that the their there these they this to was were what when where which who whom whose
    why will with did do does done can could would should may might than then them so
    if into about after before during over under also been being not no yes you your we our""".split()
)


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: OR of quoted, de-duplicated terms."""
    terms, seen = [], set()
    for t in re.findall(r"[A-Za-z0-9]+", text.lower()):
        if t in _STOP or t in seen:
            continue
        seen.add(t)
        terms.append(f'"{t}"')
    return " OR ".join(terms)


def vector_search(conn, qvec, k=10, *, ef=None, source=None, title=None):
    """KNN over the veclite table. Metadata filters are pushed into the graph search."""
    sql = "SELECT rowid, distance FROM vec_passages WHERE embedding MATCH ? AND k = ?"
    args: list = [to_blob(qvec), k]
    if ef is not None:
        sql += " AND ef = ?"
        args.append(ef)
    if source is not None:
        sql += " AND source = ?"
        args.append(source)
    if title is not None:
        sql += " AND title = ?"
        args.append(title)
    return conn.execute(sql, args).fetchall()


def bm25_search(conn, text, k=10, *, source=None, title=None):
    """BM25 over the FTS5 table (title weighted 2x, body 1x). Lower score = better."""
    q = fts_query(text)
    if not q:
        return []
    sql = (
        "SELECT f.rowid, bm25(fts_passages, 2.0, 1.0) AS score FROM fts_passages f"
        + (" JOIN passages p ON p.id = f.rowid" if (source or title) else "")
        + " WHERE fts_passages MATCH ?"
    )
    args: list = [q]
    if source is not None:
        sql += " AND p.source = ?"
        args.append(source)
    if title is not None:
        sql += " AND p.title = ?"
        args.append(title)
    sql += " ORDER BY score LIMIT ?"
    args.append(k)
    return conn.execute(sql, args).fetchall()


def rrf(*ranked_lists, k=10, c=60):
    """Reciprocal rank fusion: score(d) = sum 1 / (c + rank)."""
    scores: dict[int, float] = {}
    for lst in ranked_lists:
        for rank, (rid, _) in enumerate(lst, start=1):
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (c + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])[:k]


def hybrid_search(conn, text, qvec, k=10, *, depth=50, ef=None, source=None, title=None):
    v = vector_search(conn, qvec, depth, ef=ef if ef is not None else max(depth, 64), source=source, title=title)
    b = bm25_search(conn, text, depth, source=source, title=title)
    return rrf(v, b, k=k)


def fetch_passages(conn, ids):
    if not ids:
        return {}
    qs = ",".join("?" * len(ids))
    rows = conn.execute(f"SELECT id, title, source, text FROM passages WHERE id IN ({qs})", list(ids))
    return {r[0]: r for r in rows}


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
