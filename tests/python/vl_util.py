"""Shared helpers for the VecLite Python tests."""

from __future__ import annotations

import json
import sqlite3
from typing import Iterable, List, Optional, Sequence

import numpy as np

import veclite


def connect(path: str = ":memory:", **kw) -> sqlite3.Connection:
    """Open a connection in autocommit mode (explicit BEGIN/COMMIT) with VecLite loaded."""
    kw.setdefault("isolation_level", None)
    conn = sqlite3.connect(path, **kw)
    veclite.load(conn)
    return conn


def blob(v) -> bytes:
    return np.asarray(v, dtype="<f4").tobytes()


def unblob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<f4")


def create(conn: sqlite3.Connection, name: str, dim: int, extra: str = "", schema: str = "") -> None:
    full = f"{schema}.{name}" if schema else name
    cols = f"embedding float[{dim}]" + (", " + extra if extra else "")
    conn.execute(f"CREATE VIRTUAL TABLE {full} USING veclite({cols})")


def insert_many(conn: sqlite3.Connection, table: str, data: np.ndarray, start_id: int = 1, txn: bool = True) -> None:
    rows = [(start_id + i, blob(v)) for i, v in enumerate(data)]
    if txn:
        conn.execute("BEGIN")
    conn.executemany(f"INSERT INTO {table}(rowid, embedding) VALUES (?, ?)", rows)
    if txn:
        conn.execute("COMMIT")


def distances(data: np.ndarray, q: np.ndarray, metric: str) -> np.ndarray:
    data = data.astype(np.float64)
    q = q.astype(np.float64)
    if metric == "l2":
        return np.sqrt(((data - q) ** 2).sum(axis=1))
    if metric == "cosine":
        dn = data / np.linalg.norm(data, axis=1, keepdims=True)
        qn = q / np.linalg.norm(q)
        return 1.0 - dn @ qn
    if metric == "ip":
        return -(data @ q)
    raise ValueError(metric)


def brute_ids(data: np.ndarray, ids: np.ndarray, q: np.ndarray, k: int, metric: str) -> List[int]:
    d = distances(data, q, metric)
    order = np.argsort(d, kind="stable")[:k]
    return [int(ids[i]) for i in order]


def knn(conn, table: str, q, k: int, ef: Optional[int] = None, where: str = "", params: Sequence = ()) -> List[tuple]:
    sql = f"SELECT rowid, distance FROM {table} WHERE embedding MATCH ? AND k = ?"
    args: list = [blob(q), k]
    if ef is not None:
        sql += " AND ef = ?"
        args.append(ef)
    if where:
        sql += " AND " + where
        args += list(params)
    return conn.execute(sql, args).fetchall()


def knn_ids(*a, **kw) -> List[int]:
    return [r[0] for r in knn(*a, **kw)]


def recall(got: Iterable[int], truth: Iterable[int]) -> float:
    t = list(truth)
    return len(set(got) & set(t)) / max(len(t), 1)


def info(conn, table: str) -> dict:
    return json.loads(conn.execute("SELECT veclite_info(?)", (table,)).fetchone()[0])


def check_consistent(conn, table: str) -> dict:
    """Assert the data table and the persisted graph agree; return veclite_info."""
    nrows = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    inf = info(conn, table)
    assert inf["rows"] == nrows
    assert inf["node_count"] - inf.get("deleted", 0) == nrows, inf
    live = conn.execute(f"SELECT count(*) FROM {table}_graph WHERE flags = 0").fetchone()[0]
    assert live == nrows, (live, nrows)
    orphans = conn.execute(
        f"SELECT count(*) FROM {table}_graph g WHERE g.flags = 0 AND NOT EXISTS "
        f"(SELECT 1 FROM {table}_data d WHERE d.id = g.rid)"
    ).fetchone()[0]
    assert orphans == 0
    return inf
