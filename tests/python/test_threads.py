"""Concurrency: several threads, each with its own connection."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vl_util import blob, connect, create, insert_many, knn

DIM = 24


@pytest.fixture
def shared_db(db_path, rng):
    conn = connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    create(conn, "t", DIM, "tag integer")
    data = rng.standard_normal((5000, DIM)).astype(np.float32)
    conn.execute("BEGIN")
    conn.executemany("INSERT INTO t(rowid, embedding, tag) VALUES (?, ?, ?)",
                     [(i + 1, blob(v), i % 10) for i, v in enumerate(data)])
    conn.execute("COMMIT")
    conn.close()
    return db_path, data


def test_concurrent_readers_get_identical_results(shared_db, rng):
    path, data = shared_db
    queries = rng.standard_normal((40, DIM)).astype(np.float32)
    ref_conn = connect(path)
    expected = [knn(ref_conn, "t", q, 10) for q in queries]
    expected_f = [knn(ref_conn, "t", q, 10, where="tag = 3") for q in queries]
    ref_conn.close()

    errors = []
    barrier = threading.Barrier(8)

    def worker(seed):
        try:
            c = connect(path, check_same_thread=True)
            barrier.wait()
            order = np.random.default_rng(seed).permutation(len(queries))
            for _ in range(3):
                for i in order:
                    assert knn(c, "t", queries[i], 10) == expected[i]
                    assert knn(c, "t", queries[i], 10, where="tag = 3") == expected_f[i]
            c.close()
        except Exception as e:  # pragma: no cover - reported below
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert not errors, errors


def test_readers_while_writer_commits(shared_db, rng):
    path, data = shared_db
    stop = threading.Event()
    errors = []
    queries = rng.standard_normal((20, DIM)).astype(np.float32)
    counts = []

    def reader():
        try:
            c = connect(path, timeout=30)
            while not stop.is_set():
                for q in queries:
                    rows = knn(c, "t", q, 10)
                    assert len(rows) == 10
                    d = [r[1] for r in rows]
                    assert d == sorted(d)
                    # every returned row exists in this connection's snapshot
                    c.execute("BEGIN")
                    rows = knn(c, "t", q, 5)
                    for rid, _ in rows:
                        assert c.execute("SELECT 1 FROM t_data WHERE id = ?", (rid,)).fetchone(), rid
                    c.execute("COMMIT")
                    counts.append(1)
            c.close()
        except Exception as e:  # pragma: no cover
            errors.append(repr(e))
            stop.set()

    def writer():
        try:
            c = connect(path, timeout=30)
            r = np.random.default_rng(3)
            for batch in range(15):
                vecs = r.standard_normal((200, DIM)).astype(np.float32)
                c.execute("BEGIN IMMEDIATE")
                c.executemany("INSERT INTO t(rowid, embedding, tag) VALUES (?, ?, 0)",
                              [(100_000 + batch * 200 + i, blob(v)) for i, v in enumerate(vecs)])
                c.execute("DELETE FROM t WHERE rowid IN (SELECT id FROM t_data WHERE id <= 5000 ORDER BY id LIMIT 50)")
                c.execute("COMMIT")
            c.close()
        except Exception as e:  # pragma: no cover
            errors.append(repr(e))
        finally:
            stop.set()

    readers = [threading.Thread(target=reader) for _ in range(4)]
    w = threading.Thread(target=writer)
    for t in readers:
        t.start()
    w.start()
    w.join(timeout=300)
    for t in readers:
        t.join(timeout=300)
    assert not errors, errors
    assert counts
    c = connect(path)
    from vl_util import check_consistent

    inf = check_consistent(c, "t")
    assert inf["rows"] == 5000 + 15 * 200 - 15 * 50
    c.close()


def test_concurrent_in_memory_databases(rng):
    """Independent in-memory databases in parallel threads (shared library state must be thread safe)."""
    def job(seed):
        r = np.random.default_rng(seed)
        data = r.standard_normal((3000, 16)).astype(np.float32)
        c = connect(":memory:")
        create(c, "t", 16, "metric=cosine")
        insert_many(c, "t", data)
        q = data[17]
        got = knn(c, "t", q, 1)
        c.close()
        return got[0][0]

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(job, range(16)))
    assert results == [18] * 16
