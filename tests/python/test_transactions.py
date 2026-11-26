"""Transactions, savepoints, persistence, multiple connections, WAL and ATTACH."""

from __future__ import annotations

import sqlite3
import time

import numpy as np
import pytest

from vl_util import blob, brute_ids, check_consistent, create, info, insert_many, knn, knn_ids, recall

DIM = 8


def rows_of(conn, table="t"):
    return sorted(r[0] for r in conn.execute(f"SELECT rowid FROM {table}"))


def assert_matches_data(conn, data_by_id: dict, q, k=10, table="t"):
    """Exact KNN over the table equals numpy brute force over data_by_id."""
    ids = np.array(sorted(data_by_id))
    if len(ids) == 0:
        assert knn(conn, table, q, k, ef=0) == []
        return
    mat = np.stack([data_by_id[i] for i in ids])
    assert knn_ids(conn, table, q, k, ef=0) == brute_ids(mat, ids, q, k, "l2")
    # The graph search must also return only live rows.
    got = knn_ids(conn, table, q, k)
    assert set(got) <= set(int(i) for i in ids)


@pytest.fixture
def base(open_db, db_path, rng):
    conn = open_db(db_path)
    create(conn, "t", DIM, "tag text")
    data = rng.standard_normal((500, DIM)).astype(np.float32)
    insert_many(conn, "t", data)
    return conn, {i + 1: data[i] for i in range(500)}


def test_commit_visible(base, rng):
    conn, d = base
    v = rng.standard_normal(DIM).astype(np.float32)
    conn.execute("BEGIN")
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1000, ?)", (blob(v),))
    assert knn_ids(conn, "t", v, 1) == [1000]  # visible inside the transaction
    conn.execute("COMMIT")
    assert knn_ids(conn, "t", v, 1) == [1000]
    check_consistent(conn, "t")


def test_rollback_insert_update_delete(base, rng):
    conn, d = base
    before = info(conn, "t")
    v = rng.standard_normal(DIM).astype(np.float32) * 10
    conn.execute("BEGIN")
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1000, ?)", (blob(v),))
    conn.execute("UPDATE t SET embedding = ? WHERE rowid = 5", (blob(v + 1),))
    conn.execute("DELETE FROM t WHERE rowid BETWEEN 10 AND 60")
    conn.execute("UPDATE t SET rowid = 7777 WHERE rowid = 100")
    # query inside the transaction forces the index to absorb the changes
    assert knn_ids(conn, "t", v, 1) == [1000]
    assert 7777 in knn_ids(conn, "t", d[100], 1)
    conn.execute("ROLLBACK")
    assert rows_of(conn) == list(range(1, 501))
    assert info(conn, "t") == before
    for q in [v, v + 1, d[5], d[30], d[100]]:
        assert_matches_data(conn, d, q)
    assert knn_ids(conn, "t", d[100], 1) == [100]
    check_consistent(conn, "t")


def test_rollback_without_query_inside(base, rng):
    conn, d = base
    conn.execute("BEGIN")
    conn.executemany("INSERT INTO t(rowid, embedding) VALUES (?, ?)",
                     [(1000 + i, blob(rng.standard_normal(DIM))) for i in range(100)])
    conn.execute("DELETE FROM t WHERE rowid < 100")
    conn.execute("ROLLBACK")
    assert rows_of(conn) == list(range(1, 501))
    assert_matches_data(conn, d, rng.standard_normal(DIM))
    check_consistent(conn, "t")


def test_savepoint_rollback_to(base, rng):
    conn, d = base
    a = rng.standard_normal(DIM).astype(np.float32) * 5
    b = rng.standard_normal(DIM).astype(np.float32) * 5
    c = rng.standard_normal(DIM).astype(np.float32) * 5
    conn.execute("BEGIN")
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1001, ?)", (blob(a),))
    conn.execute("SAVEPOINT sp1")
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1002, ?)", (blob(b),))
    conn.execute("DELETE FROM t WHERE rowid = 1")
    assert knn_ids(conn, "t", b, 1) == [1002]  # index absorbed sp1 changes
    conn.execute("SAVEPOINT sp2")
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1003, ?)", (blob(c),))
    conn.execute("ROLLBACK TO sp1")
    assert knn_ids(conn, "t", a, 1) == [1001]
    assert 1002 not in knn_ids(conn, "t", b, 5)
    assert 1003 not in knn_ids(conn, "t", c, 5)
    assert knn_ids(conn, "t", d[1], 1) == [1]
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1004, ?)", (blob(c),))
    conn.execute("RELEASE sp1")
    conn.execute("COMMIT")
    expect = dict(d)
    expect[1001] = a
    expect[1004] = c
    assert rows_of(conn) == sorted(expect)
    for q in (a, b, c, d[1]):
        assert_matches_data(conn, expect, q)
    check_consistent(conn, "t")


def test_savepoint_without_query_inside(base, rng):
    conn, d = base
    a = rng.standard_normal(DIM).astype(np.float32) * 5
    conn.execute("BEGIN")
    conn.execute("SAVEPOINT s")
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (2000, ?)", (blob(a),))
    conn.execute("ROLLBACK TO s")
    conn.execute("RELEASE s")
    conn.execute("COMMIT")
    assert 2000 not in rows_of(conn)
    assert_matches_data(conn, d, a)
    check_consistent(conn, "t")


def test_nested_savepoints_outer_rollback(base, rng):
    conn, d = base
    conn.execute("SAVEPOINT outer_sp")  # acts as BEGIN
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (3000, ?)", (blob(np.ones(DIM)),))
    conn.execute("SAVEPOINT inner_sp")
    conn.execute("DELETE FROM t WHERE rowid = 2")
    knn(conn, "t", np.ones(DIM), 3)
    conn.execute("RELEASE inner_sp")
    conn.execute("ROLLBACK TO outer_sp")
    conn.execute("RELEASE outer_sp")
    assert rows_of(conn) == list(range(1, 501))
    assert_matches_data(conn, d, np.ones(DIM))
    check_consistent(conn, "t")


def test_failing_statement_mid_transaction(base, rng):
    conn, d = base
    a = rng.standard_normal(DIM).astype(np.float32) * 5
    conn.execute("BEGIN")
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1001, ?)", (blob(a),))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO t(rowid, embedding) VALUES (1002, '[1, 2]')")  # wrong dim
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO t(rowid, embedding) VALUES (1001, ?)", (blob(a),))  # duplicate rowid
    # a multi-row statement that fails halfway is rolled back as a unit
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO t(rowid, embedding) VALUES (5001, ?), (5002, '[1]')", (blob(a),))
    assert conn.execute("SELECT count(*) FROM t WHERE rowid >= 5000").fetchone()[0] == 0
    assert conn.in_transaction
    conn.execute("COMMIT")
    expect = dict(d)
    expect[1001] = a
    assert rows_of(conn) == sorted(expect)
    assert_matches_data(conn, expect, a)
    check_consistent(conn, "t")


def test_multirow_insert_failure_rolls_back_statement(base, rng):
    conn, d = base
    a = blob(rng.standard_normal(DIM))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO t(rowid, embedding) VALUES (6001, ?), (6002, ?), (6003, '[1]')", (a, a))
    assert conn.execute("SELECT count(*) FROM t WHERE rowid > 6000").fetchone()[0] == 0
    assert_matches_data(conn, d, np.frombuffer(a, dtype="<f4"))
    check_consistent(conn, "t")


def test_python_implicit_transactions(db_path, rng):
    import veclite

    conn = sqlite3.connect(db_path)  # legacy implicit-BEGIN mode
    veclite.load(conn)
    conn.execute("CREATE VIRTUAL TABLE t USING veclite(embedding float[4])")
    data = rng.standard_normal((100, 4)).astype(np.float32)
    with conn:
        conn.executemany("INSERT INTO t(rowid, embedding) VALUES (?, ?)", [(i + 1, blob(v)) for i, v in enumerate(data)])
    try:
        with conn:
            conn.execute("DELETE FROM t")
            raise RuntimeError("abort")
    except RuntimeError:
        pass
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 100
    assert knn_ids(conn, "t", data[3], 1) == [4]
    conn.close()


@pytest.mark.slow
def test_bulk_executemany_100k(open_db, db_path, rng, report_timing):
    n, dim = 100_000, 64
    data = rng.standard_normal((n, dim)).astype(np.float32)
    conn = open_db(db_path)
    create(conn, "t", dim)
    rows = [(i + 1, data[i].tobytes()) for i in range(n)]
    t0 = time.perf_counter()
    conn.execute("BEGIN")
    conn.executemany("INSERT INTO t(rowid, embedding) VALUES (?, ?)", rows)
    t1 = time.perf_counter()
    conn.execute("COMMIT")
    t2 = time.perf_counter()
    report_timing(
        "bulk load 100k x 64d (one transaction)",
        f"executemany {t1 - t0:.2f}s + COMMIT/graph build {t2 - t1:.2f}s = {t2 - t0:.2f}s "
        f"({n / (t2 - t0):,.0f} vectors/s)",
    )
    inf = check_consistent(conn, "t")
    assert inf["node_count"] == n and inf.get("deleted", 0) == 0, inf
    ids = np.arange(1, n + 1)
    qs = rng.standard_normal((20, dim)).astype(np.float32)
    truth = [brute_ids(data, ids, q, 10, "l2") for q in qs]
    t3 = time.perf_counter()
    got = [knn_ids(conn, "t", q, 10, ef=128) for q in qs]
    t4 = time.perf_counter()
    r128 = float(np.mean([recall(g, t) for g, t in zip(got, truth)]))
    r400 = float(np.mean([recall(knn_ids(conn, "t", q, 10, ef=400), t) for q, t in zip(qs, truth)]))
    report_timing(
        "100k x 64d query",
        f"ef=128: {(t4 - t3) / len(qs) * 1000:.2f} ms/query, recall@10 {r128:.3f}; ef=400 recall@10 {r400:.3f} "
        "(i.i.d. gaussian 64-d data is a hard case)",
    )
    assert r128 >= 0.7
    assert r400 >= 0.9
    conn.close()
    # reopen: graph is loaded, not rebuilt
    conn = open_db(db_path)
    t5 = time.perf_counter()
    knn(conn, "t", qs[0], 10)
    report_timing("100k x 64d reopen + first query", f"{time.perf_counter() - t5:.2f}s")
    assert info(conn, "t")["gen"] == inf["gen"]


def test_persistence_across_reopen(open_db, db_path, rng):
    data = rng.standard_normal((1000, DIM)).astype(np.float32)
    conn = open_db(db_path)
    create(conn, "t", DIM, "tag text, metric=cosine, M=8, ef_search=32")
    conn.execute("BEGIN")
    conn.executemany("INSERT INTO t(rowid, embedding, tag) VALUES (?, ?, ?)",
                     [(i + 1, blob(v), f"x{i % 3}") for i, v in enumerate(data)])
    conn.execute("COMMIT")
    conn.execute("DELETE FROM t WHERE rowid <= 100")
    q = rng.standard_normal(DIM).astype(np.float32)
    before = knn(conn, "t", q, 10)
    before_f = knn(conn, "t", q, 10, where="tag = 'x1'")
    inf = info(conn, "t")
    conn.close()

    conn = open_db(db_path)
    assert info(conn, "t") == inf
    assert knn(conn, "t", q, 10) == before
    assert knn(conn, "t", q, 10, where="tag = 'x1'") == before_f
    assert info(conn, "t")["gen"] == inf["gen"]  # loaded from disk, no rebuild
    assert inf["metric"] == "cosine" and inf["M"] == 8
    ids = np.arange(101, 1001)
    assert knn_ids(conn, "t", q, 10, ef=0) == brute_ids(data[100:], ids, q, 10, "cosine")
    conn.execute("INSERT INTO t(rowid, embedding, tag) VALUES (5000, ?, 'new')", (blob(q),))
    conn.close()
    conn = open_db(db_path)
    assert knn(conn, "t", q, 1) == [(5000, pytest.approx(0.0, abs=1e-6))]
    check_consistent(conn, "t")


def test_graph_shadow_table_deleted_is_rebuilt(open_db, db_path, rng):
    data = rng.standard_normal((300, DIM)).astype(np.float32)
    conn = open_db(db_path)
    create(conn, "t", DIM)
    insert_many(conn, "t", data)
    conn.close()
    raw = sqlite3.connect(db_path)
    raw.execute("DELETE FROM t_graph")
    raw.commit()
    raw.close()
    conn = open_db(db_path)
    q = rng.standard_normal(DIM).astype(np.float32)
    assert knn_ids(conn, "t", q, 10) == brute_ids(data, np.arange(1, 301), q, 10, "l2")


def test_two_connections_writer_and_reader(open_db, db_path, rng):
    w = open_db(db_path)
    create(w, "t", DIM)
    data = rng.standard_normal((200, DIM)).astype(np.float32)
    insert_many(w, "t", data)
    r = open_db(db_path)
    q = data[10]
    assert knn_ids(r, "t", q, 1) == [11]  # reader loads the index

    v = rng.standard_normal(DIM).astype(np.float32) * 10
    w.execute("BEGIN")
    w.execute("INSERT INTO t(rowid, embedding) VALUES (999, ?)", (blob(v),))
    # uncommitted: reader does not see it
    assert 999 not in knn_ids(r, "t", v, 3)
    w.execute("COMMIT")
    assert knn_ids(r, "t", v, 1) == [999]
    w.execute("DELETE FROM t WHERE rowid = 11")
    assert 11 not in knn_ids(r, "t", q, 5)
    w.execute("UPDATE t SET embedding = ? WHERE rowid = 12", (blob(v + 0.5),))
    assert knn_ids(r, "t", v + 0.5, 1) == [12]
    # reader writes too; writer sees it
    r.execute("INSERT INTO t(rowid, embedding) VALUES (1001, ?)", (blob(-v),))
    assert knn_ids(w, "t", -v, 1) == [1001]
    check_consistent(r, "t")
    check_consistent(w, "t")


def test_wal_mode(open_db, db_path, rng):
    w = open_db(db_path)
    assert w.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    create(w, "t", DIM)
    data = rng.standard_normal((300, DIM)).astype(np.float32)
    insert_many(w, "t", data)
    r = open_db(db_path)
    assert knn_ids(r, "t", data[0], 1) == [1]
    # reader holds a read transaction (snapshot) while the writer commits
    r.execute("BEGIN")
    assert knn_ids(r, "t", data[1], 1) == [2]
    v = np.full(DIM, 9.0, dtype=np.float32)
    w.execute("INSERT INTO t(rowid, embedding) VALUES (777, ?)", (blob(v),))
    w.execute("DELETE FROM t WHERE rowid = 3")
    assert 777 not in knn_ids(r, "t", v, 3)  # snapshot isolation
    assert knn_ids(r, "t", data[2], 1) == [3]
    r.execute("COMMIT")
    assert knn_ids(r, "t", v, 1) == [777]
    assert 3 not in knn_ids(r, "t", data[2], 3)
    w.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    check_consistent(r, "t")
    w.close()
    r.close()
    c = open_db(db_path)
    assert knn_ids(c, "t", v, 1) == [777]
    check_consistent(c, "t")


def test_attach_database(open_db, tmp_path, rng):
    main = open_db(str(tmp_path / "main.db"))
    aux_path = str(tmp_path / "aux.db")
    main.execute("ATTACH DATABASE ? AS aux", (aux_path,))
    create(main, "docs", DIM, "tag text", schema="aux")
    data = rng.standard_normal((400, DIM)).astype(np.float32)
    main.execute("BEGIN")
    main.executemany("INSERT INTO aux.docs(rowid, embedding, tag) VALUES (?, ?, ?)",
                     [(i + 1, blob(v), "even" if i % 2 == 0 else "odd") for i, v in enumerate(data)])
    main.execute("COMMIT")
    names_aux = {r[0] for r in main.execute("SELECT name FROM aux.sqlite_master")}
    names_main = {r[0] for r in main.execute("SELECT name FROM main.sqlite_master")}
    assert {"docs", "docs_data", "docs_graph", "docs_meta"} <= names_aux
    assert not names_main & {"docs", "docs_data", "docs_graph", "docs_meta"}
    q = rng.standard_normal(DIM).astype(np.float32)
    ids = np.arange(1, 401)
    assert knn_ids(main, "aux.docs", q, 10, ef=0) == brute_ids(data, ids, q, 10, "l2")
    even = (ids - 1) % 2 == 0
    assert knn_ids(main, "aux.docs", q, 10, ef=0, where="tag = 'even'") == brute_ids(data[even], ids[even], q, 10, "l2")
    # same table name in main does not clash
    create(main, "docs", DIM)
    main.execute("INSERT INTO main.docs(rowid, embedding) VALUES (1, ?)", (blob(q),))
    assert knn_ids(main, "main.docs", q, 5) == [1]
    assert len(knn_ids(main, "aux.docs", q, 5)) == 5
    main.execute("DELETE FROM aux.docs WHERE rowid <= 200")
    main.execute("DETACH DATABASE aux")

    other = open_db(aux_path)
    assert other.execute("SELECT count(*) FROM docs").fetchone()[0] == 200
    assert knn_ids(other, "docs", q, 10, ef=0) == brute_ids(data[200:], ids[200:], q, 10, "l2")
    check_consistent(other, "docs")


def test_attach_in_memory_temp(conn, rng):
    conn.execute("ATTACH DATABASE ':memory:' AS mem2")
    create(conn, "v", 4, schema="mem2")
    conn.execute("INSERT INTO mem2.v(rowid, embedding) VALUES (1, '[1,2,3,4]')")
    assert knn_ids(conn, "mem2.v", [1, 2, 3, 4], 1) == [1]
    create(conn, "tv", 4, schema="temp")
    conn.execute("INSERT INTO temp.tv(rowid, embedding) VALUES (3, '[1,2,3,4]')")
    assert knn_ids(conn, "temp.tv", [1, 2, 3, 4], 1) == [3]


def test_drop_table_in_rolled_back_transaction(open_db, db_path, rng):
    conn = open_db(db_path)
    create(conn, "t", DIM)
    data = rng.standard_normal((50, DIM)).astype(np.float32)
    insert_many(conn, "t", data)
    conn.execute("BEGIN")
    conn.execute("DROP TABLE t")
    conn.execute("ROLLBACK")
    assert knn_ids(conn, "t", data[0], 1) == [1]
    check_consistent(conn, "t")


def test_veclite_info_on_attached_table(conn):
    conn.execute("ATTACH DATABASE ':memory:' AS aux")
    create(conn, "docs", 2, schema="aux")
    conn.execute("INSERT INTO aux.docs(rowid, embedding) VALUES (1, '[1, 1]')")
    # unqualified name resolves through the attached schema
    assert info(conn, "docs")["rows"] == 1


def test_veclite_info_schema_qualified(conn):
    conn.execute("ATTACH DATABASE ':memory:' AS aux")
    create(conn, "docs", 2, schema="aux")
    conn.execute("INSERT INTO aux.docs(rowid, embedding) VALUES (1, '[1, 1]')")
    assert info(conn, "aux.docs")["rows"] == 1
