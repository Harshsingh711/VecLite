"""LangChain vector store backed by a VecLite virtual table.

Requires the ``langchain`` extra (``pip install veclite[langchain]``)::

    from veclite.langchain import VecLiteVectorStore

    store = VecLiteVectorStore.from_texts(
        texts, embedding, metadatas=metas,
        connection="app.db", table="notes", metadata_columns={"year": "integer", "source": "text"},
    )
    store.similarity_search("query", k=4, filter={"year": {"$gte": 2020}, "source": "news"})

Storage: one ``veclite`` virtual table with the embedding column, the internal
columns ``lc_id`` (document id), ``lc_text`` (page content) and ``lc_meta``
(JSON of all metadata), plus one column per declared metadata field. Filters on
declared columns with ``$eq``/``$ne``/``$gt``/``$gte``/``$lt``/``$lte`` (and
``$in``) are pushed into the graph search; anything else is evaluated in Python
on over-fetched candidates.

Filter language: ``{"field": value}`` (equality), ``{"field": {"$op": value}}``
with ``$eq $ne $gt $gte $lt $lte $in $nin $exists``, and ``$and`` / ``$or`` /
``$not`` combinators. Several keys in one dict are ANDed. Like SQL, a missing or
null field matches no comparison (not even ``$ne``/``$nin``); use
``{"$exists": False}`` to select it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from . import deserialize_float32, load, serialize_float32

__all__ = ["VecLiteVectorStore"]

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED = {"embedding", "lc_id", "lc_text", "lc_meta", "distance", "k", "ef", "rowid"}
_SQL_TYPES = {"text", "integer", "real", "blob", "any", ""}
_PUSH_OPS = {"$eq": "=", "$ne": "!=", "$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}
_ALL_OPS = set(_PUSH_OPS) | {"$in", "$nin", "$exists"}

Filter = Mapping[str, Any]


def _check_ident(name: str, what: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"invalid {what} name {name!r}: use letters, digits and underscores")
    return name


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


# ---------------------------------------------------------------- filter evaluation


def _cmp(op: str, have: Any, want: Any) -> bool:
    if have is None:
        return False
    try:
        if op == "$eq":
            return bool(have == want)
        if op == "$ne":
            return bool(have != want)
        if op == "$gt":
            return bool(have > want)
        if op == "$gte":
            return bool(have >= want)
        if op == "$lt":
            return bool(have < want)
        if op == "$lte":
            return bool(have <= want)
        if op == "$in":
            return have in list(want)
        if op == "$nin":
            return have not in list(want)
    except TypeError:
        return False
    raise ValueError(f"unsupported filter operator {op!r}")


def _matches(meta: Mapping[str, Any], flt: Filter) -> bool:
    for key, cond in flt.items():
        if key == "$and":
            if not all(_matches(meta, c) for c in cond):
                return False
        elif key == "$or":
            if not any(_matches(meta, c) for c in cond):
                return False
        elif key == "$not":
            if _matches(meta, cond):
                return False
        elif key.startswith("$"):
            raise ValueError(f"unsupported filter operator {key!r}")
        elif isinstance(cond, Mapping):
            have = meta.get(key)
            for op, want in cond.items():
                if op == "$exists":
                    if (have is not None) != bool(want):
                        return False
                elif op not in _ALL_OPS:
                    raise ValueError(f"unsupported filter operator {op!r}")
                elif not _cmp(op, have, want):
                    return False
        else:
            if not _cmp("$eq", meta.get(key), cond):
                return False
    return True


def _validate(flt: Filter) -> None:
    for key, cond in flt.items():
        if key in ("$and", "$or"):
            if not isinstance(cond, (list, tuple)):
                raise ValueError(f"{key} expects a list of filters")
            for c in cond:
                _validate(c)
        elif key == "$not":
            _validate(cond)
        elif key.startswith("$"):
            raise ValueError(f"unsupported filter operator {key!r}")
        elif isinstance(cond, Mapping):
            for op, want in cond.items():
                if op not in _ALL_OPS:
                    raise ValueError(f"unsupported filter operator {op!r}")
                if op in ("$in", "$nin") and not isinstance(want, (list, tuple, set, frozenset)):
                    raise ValueError(f"{op} expects a list")


class _Plan:
    """A filter split into graph-search constraints and a Python residual."""

    def __init__(self) -> None:
        self.sql: List[Tuple[str, str, Any]] = []  # (column, sql op, value)
        self.in_col: Optional[Tuple[str, List[Any]]] = None  # one $in fanned out into several searches
        self.residual = False  # True: evaluate the full filter in Python too


def _sql_value(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    return v


def _pushable_scalar(v: Any) -> bool:
    return v is not None and isinstance(v, (str, int, float, bool))


def _plan(flt: Optional[Filter], columns: Mapping[str, str]) -> _Plan:
    plan = _Plan()
    if not flt:
        return plan
    _validate(flt)
    for key, cond in flt.items():
        if key == "$and" and all(isinstance(c, Mapping) for c in cond):
            sub = [_plan(c, columns) for c in cond]
            for p in sub:
                plan.sql += p.sql
                if p.in_col and plan.in_col is None:
                    plan.in_col = p.in_col
                elif p.in_col:
                    plan.residual = True
                plan.residual |= p.residual
            continue
        if key.startswith("$") or key not in columns:
            plan.residual = True
            continue
        conds = cond if isinstance(cond, Mapping) else {"$eq": cond}
        for op, want in conds.items():
            if op in _PUSH_OPS and _pushable_scalar(want):
                plan.sql.append((key, _PUSH_OPS[op], _sql_value(want)))
            elif op == "$in" and plan.in_col is None and all(_pushable_scalar(w) for w in want):
                plan.in_col = (key, [_sql_value(w) for w in want])
            else:
                plan.residual = True
    return plan


# ---------------------------------------------------------------- the store


class VecLiteVectorStore(VectorStore):
    """LangChain ``VectorStore`` stored in a VecLite virtual table inside SQLite.

    Args:
        embedding: the embedding model.
        connection: an open ``sqlite3.Connection`` or a database path. The
            extension is loaded automatically if it is not loaded yet.
        table: name of the virtual table (created on first insert if missing).
        metadata_columns: metadata fields stored in their own typed, indexed
            columns (``{"year": "integer", "source": "text"}`` or a list of
            names). Filters on these fields are applied during the graph search.
            Ignored if the table already exists (its columns are reused).
        metric: ``"cosine"`` (default), ``"l2"`` or ``"ip"``.
        table_options: extra ``CREATE VIRTUAL TABLE`` options such as
            ``{"M": 16, "ef_construction": 200, "quant": "sq8"}``.
        ef_search: per-query ``ef`` (``None`` = table default, ``0`` = exact).
    """

    def __init__(
        self,
        embedding: Embeddings,
        connection: Union[sqlite3.Connection, str] = ":memory:",
        table: str = "langchain",
        metadata_columns: Union[Mapping[str, str], Sequence[str], None] = None,
        metric: str = "cosine",
        table_options: Optional[Mapping[str, Any]] = None,
        ef_search: Optional[int] = None,
    ) -> None:
        self._embedding = embedding
        if isinstance(connection, sqlite3.Connection):
            self._conn = connection
        else:
            self._conn = sqlite3.connect(connection, check_same_thread=False)
        self._ensure_loaded()
        self.table = _check_ident(table, "table")
        self.metric = metric.lower()
        if self.metric not in ("cosine", "l2", "ip"):
            raise ValueError("metric must be 'cosine', 'l2' or 'ip'")
        self.table_options = dict(table_options or {})
        self.ef_search = ef_search
        cols: Dict[str, str] = {}
        if metadata_columns is not None:
            items = metadata_columns.items() if isinstance(metadata_columns, Mapping) else ((c, "") for c in metadata_columns)
            for name, typ in items:
                _check_ident(name, "metadata column")
                if name.lower() in _RESERVED:
                    raise ValueError(f"metadata column name {name!r} is reserved")
                typ = (typ or "").lower()
                if typ not in _SQL_TYPES:
                    raise ValueError(f"unsupported column type {typ!r} for {name!r}")
                cols[name] = typ
        self.metadata_columns = cols
        self.dim: Optional[int] = None
        self._reflect()

    # -------------------------------------------------------------- plumbing

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def _ensure_loaded(self) -> None:
        try:
            self._conn.execute("SELECT veclite_version()").fetchone()
        except sqlite3.OperationalError:
            load(self._conn)

    def _exists(self) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (self.table,)
        ).fetchone()
        return row is not None

    def _reflect(self) -> None:
        """Adopt the dimension and metadata columns of an existing table."""
        if not self._exists():
            return
        meta = dict(self._conn.execute(f"SELECT k, v FROM {_q(self.table + '_meta')}").fetchall())
        self.dim = int(meta["dim"])
        self.metric = str(meta.get("metric", self.metric))
        cols: Dict[str, str] = {}
        for _cid, name, typ, *_ in self._conn.execute(f"PRAGMA table_info({_q(self.table + '_data')})"):
            if name in ("id", "vec", "lc_id", "lc_text", "lc_meta"):
                continue
            cols[name] = (typ or "").lower()
        self.metadata_columns = cols

    def _create(self, dim: int) -> None:
        parts = [f"embedding float[{int(dim)}]", "lc_id text", "lc_text text", "lc_meta text"]
        parts += [f"{_q(n)} {t}".rstrip() for n, t in self.metadata_columns.items()]
        parts.append(f"metric={self.metric}")
        for k, v in self.table_options.items():
            _check_ident(str(k), "option")
            if not re.match(r"^[A-Za-z0-9_.]+$", str(v)):
                raise ValueError(f"invalid value for option {k!r}: {v!r}")
            parts.append(f"{k}={v}")
        with self._conn:
            self._conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS {_q(self.table)} USING veclite({', '.join(parts)})")
        self.dim = int(dim)

    def _row_to_doc(self, lc_id: str, text: str, meta_json: Optional[str]) -> Document:
        meta = json.loads(meta_json) if meta_json else {}
        return Document(id=lc_id, page_content=text or "", metadata=meta)

    # -------------------------------------------------------------- writes

    def add_embeddings(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
        ids: Optional[Sequence[Optional[str]]] = None,
    ) -> List[str]:
        """Insert precomputed embeddings. Existing ids are replaced (upsert)."""
        n = len(texts)
        if len(embeddings) != n:
            raise ValueError("texts and embeddings must have the same length")
        if metadatas is not None and len(metadatas) != n:
            raise ValueError("texts and metadatas must have the same length")
        if ids is not None and len(ids) != n:
            raise ValueError("texts and ids must have the same length")
        if n == 0:
            return []
        if self.dim is None:
            self._create(len(embeddings[0]))
        out_ids = [str(i) if i is not None else str(uuid.uuid4()) for i in (ids or [None] * n)]
        mcols = list(self.metadata_columns)
        cols = ", ".join(["embedding", "lc_id", "lc_text", "lc_meta"] + [_q(c) for c in mcols])
        marks = ", ".join(["?"] * (4 + len(mcols)))
        rows = []
        for i in range(n):
            meta = dict(metadatas[i] or {}) if metadatas is not None else {}
            vals = [_sql_value(meta.get(c)) for c in mcols]
            rows.append(
                [serialize_float32(embeddings[i]), out_ids[i], texts[i], json.dumps(meta, ensure_ascii=False, default=str)]
                + vals
            )
        with self._conn:
            self._delete_ids(out_ids)
            self._conn.executemany(f"INSERT INTO {_q(self.table)}({cols}) VALUES ({marks})", rows)
        return out_ids

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        *,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        texts = list(texts)
        if not texts:
            return []
        vectors = self._embedding.embed_documents(texts)
        return self.add_embeddings(texts, vectors, metadatas, ids)

    def _rowids_for(self, ids: Sequence[str]) -> List[int]:
        out: List[int] = []
        data = _q(self.table + "_data")
        for start in range(0, len(ids), 500):
            chunk = list(ids[start : start + 500])
            marks = ", ".join("?" * len(chunk))
            out += [r[0] for r in self._conn.execute(f"SELECT id FROM {data} WHERE lc_id IN ({marks})", chunk)]
        return out

    def _delete_ids(self, ids: Sequence[str]) -> int:
        rowids = self._rowids_for(ids)
        self._conn.executemany(f"DELETE FROM {_q(self.table)} WHERE rowid = ?", [(r,) for r in rowids])
        return len(rowids)

    def delete(self, ids: Optional[List[str]] = None, **kwargs: Any) -> Optional[bool]:
        """Delete documents by id (all documents if ``ids`` is None)."""
        if self.dim is None:
            return True
        with self._conn:
            if ids is None:
                self._conn.execute(f"DELETE FROM {_q(self.table)}")
            else:
                self._delete_ids([str(i) for i in ids])
        return True

    def get_by_ids(self, ids: Sequence[str], /) -> List[Document]:
        if self.dim is None or not ids:
            return []
        data = _q(self.table + "_data")
        found: Dict[str, Document] = {}
        ids = [str(i) for i in ids]
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            marks = ", ".join("?" * len(chunk))
            for lc_id, text, meta in self._conn.execute(
                f"SELECT lc_id, lc_text, lc_meta FROM {data} WHERE lc_id IN ({marks})", chunk
            ):
                found[lc_id] = self._row_to_doc(lc_id, text, meta)
        return [found[i] for i in ids if i in found]

    def __len__(self) -> int:
        if self.dim is None:
            return 0
        return int(self._conn.execute(f"SELECT count(*) FROM {_q(self.table + '_data')}").fetchone()[0])

    # -------------------------------------------------------------- search

    def _knn(
        self, vec: bytes, k: int, sql: List[Tuple[str, str, Any]], ef: Optional[int], with_vectors: bool = False
    ) -> List[Tuple[float, str, str, Optional[str], Optional[bytes]]]:
        where = ["embedding MATCH ?", "k = ?"]
        params: List[Any] = [vec, int(k)]
        if ef is not None:
            where.append("ef = ?")
            params.append(int(ef))
        for col, op, val in sql:
            where.append(f"{_q(col)} {op} ?")
            params.append(val)
        sel = "distance, lc_id, lc_text, lc_meta" + (", embedding" if with_vectors else ", NULL")
        q = f"SELECT {sel} FROM {_q(self.table)} WHERE {' AND '.join(where)} ORDER BY distance"
        return [tuple(r) for r in self._conn.execute(q, params)]  # type: ignore[misc]

    def _search(
        self,
        embedding: Sequence[float],
        k: int,
        filter: Optional[Filter],
        ef: Optional[int],
        with_vectors: bool = False,
    ) -> List[Tuple[float, str, str, Optional[str], Optional[bytes]]]:
        if self.dim is None or k <= 0:
            return []
        vec = serialize_float32(embedding)
        ef = self.ef_search if ef is None else ef
        plan = _plan(filter, self.metadata_columns)
        total = len(self)
        fetch = k if not plan.residual else min(max(4 * k, 32), total)
        while True:
            if plan.in_col is not None:
                col, values = plan.in_col
                rows: List[Any] = []
                for v in dict.fromkeys(values):  # dedupe, keep order
                    rows += self._knn(vec, fetch, plan.sql + [(col, "=", v)], ef, with_vectors)
                rows.sort(key=lambda r: r[0])
            else:
                rows = self._knn(vec, fetch, plan.sql, ef, with_vectors)
            if plan.residual and filter:
                kept = [r for r in rows if _matches(json.loads(r[3]) if r[3] else {}, filter)]
            else:
                kept = rows
            exhausted = fetch >= total or (plan.in_col is None and len(rows) < fetch)
            if len(kept) >= k or exhausted or not plan.residual:
                return kept[:k]
            fetch = min(fetch * 4, total)

    def similarity_search_with_score_by_vector(
        self, embedding: List[float], k: int = 4, filter: Optional[Filter] = None, ef: Optional[int] = None, **kwargs: Any
    ) -> List[Tuple[Document, float]]:
        """Return ``(document, distance)`` pairs, closest first (smaller distance = more similar)."""
        return [(self._row_to_doc(i, t, m), float(d)) for d, i, t, m, _ in self._search(embedding, k, filter, ef)]

    def similarity_search_with_score(
        self, query: str, k: int = 4, filter: Optional[Filter] = None, ef: Optional[int] = None, **kwargs: Any
    ) -> List[Tuple[Document, float]]:
        return self.similarity_search_with_score_by_vector(self._embedding.embed_query(query), k, filter, ef)

    def similarity_search_by_vector(
        self, embedding: List[float], k: int = 4, filter: Optional[Filter] = None, ef: Optional[int] = None, **kwargs: Any
    ) -> List[Document]:
        return [d for d, _ in self.similarity_search_with_score_by_vector(embedding, k, filter, ef)]

    def similarity_search(
        self, query: str, k: int = 4, filter: Optional[Filter] = None, ef: Optional[int] = None, **kwargs: Any
    ) -> List[Document]:
        return [d for d, _ in self.similarity_search_with_score(query, k, filter, ef)]

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        if self.metric == "cosine":
            return lambda d: 1.0 - d
        if self.metric == "l2":
            return self._euclidean_relevance_score_fn
        return self._max_inner_product_relevance_score_fn

    def max_marginal_relevance_search_by_vector(
        self,
        embedding: List[float],
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: Optional[Filter] = None,
        **kwargs: Any,
    ) -> List[Document]:
        import numpy as np
        from langchain_core.vectorstores.utils import maximal_marginal_relevance

        rows = self._search(embedding, max(fetch_k, k), filter, kwargs.get("ef"), with_vectors=True)
        if not rows:
            return []
        vecs = [deserialize_float32(r[4]) for r in rows]  # type: ignore[arg-type]
        picked = maximal_marginal_relevance(np.array(embedding, dtype=np.float32), vecs, lambda_mult=lambda_mult, k=k)
        return [self._row_to_doc(rows[i][1], rows[i][2], rows[i][3]) for i in picked]

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: Optional[Filter] = None,
        **kwargs: Any,
    ) -> List[Document]:
        return self.max_marginal_relevance_search_by_vector(
            self._embedding.embed_query(query), k, fetch_k, lambda_mult, filter, **kwargs
        )

    # -------------------------------------------------------------- constructors

    @classmethod
    def from_texts(
        cls,
        texts: List[str],
        embedding: Embeddings,
        metadatas: Optional[List[dict]] = None,
        *,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> "VecLiteVectorStore":
        store = cls(embedding=embedding, **kwargs)
        store.add_texts(texts, metadatas, ids=ids)
        return store
