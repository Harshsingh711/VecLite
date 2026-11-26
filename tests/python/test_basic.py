"""Core SQL behaviour: inserts, queries, updates, deletes, errors, functions."""

from __future__ import annotations

import json
import math
import sqlite3
import struct

import numpy as np
import pytest

from vl_util import blob, brute_ids, check_consistent, create, distances, info, insert_many, knn, knn_ids, unblob


@pytest.fixture
def small(conn, rng):
    """200 random 8-d vectors with rowids 1..200 in table t (l2)."""
    data = rng.standard_normal((200, 8)).astype(np.float32)
    create(conn, "t", 8, "title text, year integer")
    conn.execute("BEGIN")
    conn.executemany(
        "INSERT INTO t(rowid, embedding, title, year) VALUES (?, ?, ?, ?)",
        [(i + 1, blob(v), f"doc{i + 1}", 2000 + i % 25) for i, v in enumerate(data)],
    )
    conn.execute("COMMIT")
    return conn, data, np.arange(1, 201)


# ---------------------------------------------------------------- JSON vs blob


def test_json_and_blob_inputs_are_equivalent(conn, rng):
    data = rng.standard_normal((50, 16)).astype(np.float32)
    create(conn, "a", 16)
    create(conn, "b", 16)
    conn.execute("BEGIN")
    for i, v in enumerate(data):
        conn.execute("INSERT INTO a(rowid, embedding) VALUES (?, ?)", (i + 1, blob(v)))
        # repr of a float32 round-trips exactly
        js = "[" + ", ".join(repr(float(x)) for x in v) + "]"
        conn.execute("INSERT INTO b(rowid, embedding) VALUES (?, ?)", (i + 1, js))
    conn.execute("COMMIT")
    for i in range(50):
        ea = conn.execute("SELECT embedding FROM a WHERE rowid = ?", (i + 1,)).fetchone()[0]
        eb = conn.execute("SELECT embedding FROM b WHERE rowid = ?", (i + 1,)).fetchone()[0]
        assert ea == eb == blob(data[i])
    for q in rng.standard_normal((10, 16)).astype(np.float32):
        qjson = json.dumps([float(x) for x in q])
        ra = conn.execute("SELECT rowid, distance FROM a WHERE embedding MATCH ? AND k = 10", (blob(q),)).fetchall()
        rb = conn.execute("SELECT rowid, distance FROM b WHERE embedding MATCH ? AND k = 10", (qjson,)).fetchall()
        assert ra == rb


def test_json_shortest_float32_repr_is_exact(conn, rng):
    """Shortest float32 decimal strings (numpy's str(np.float32)) parse to the same float32."""
    vals = rng.standard_normal(2000).astype(np.float32)
    vals = np.concatenate([vals, np.array([1e-30, 3.4e38, -1.17549435e-38, 1e-45, 0.1, 1 / 3], dtype=np.float32)])
    js = "[" + ",".join(str(x) for x in vals) + "]"
    got = conn.execute("SELECT veclite_from_json(?)", (js,)).fetchone()[0]
    mism = np.nonzero(unblob(got) != vals)[0]
    assert len(mism) == 0, [(str(vals[i]), float(unblob(got)[i])) for i in mism[:5]]


def test_json_number_formats(conn):
    b = conn.execute("SELECT veclite_from_json(' [ 1 , -2.5e0,3E-1 ,+4, .5 ] ')").fetchone()[0]
    assert np.allclose(unblob(b), [1, -2.5, 0.3, 4, 0.5])


def test_stored_vector_is_returned_as_blob(conn):
    create(conn, "t", 3)
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1, '[1, 2, 3]')")
    (e,) = conn.execute("SELECT embedding FROM t WHERE rowid = 1").fetchone()
    assert isinstance(e, bytes) and unblob(e).tolist() == [1, 2, 3]


# ---------------------------------------------------------------- query shapes


def test_k_query_matches_brute_force(small, rng):
    conn, data, ids = small
    for q in rng.standard_normal((20, 8)).astype(np.float32):
        rows = knn(conn, "t", q, 10)
        assert [r[0] for r in rows] == brute_ids(data, ids, q, 10, "l2")
        d = distances(data, q, "l2")
        for rid, dist in rows:
            assert dist == pytest.approx(d[rid - 1], rel=1e-4, abs=1e-5)


def test_results_sorted_by_distance(small, rng):
    conn, data, ids = small
    rows = knn(conn, "t", rng.standard_normal(8), 50)
    dist = [r[1] for r in rows]
    assert dist == sorted(dist) and len(rows) == 50


def test_limit_instead_of_k(small, rng):
    conn, data, ids = small
    q = rng.standard_normal(8).astype(np.float32)
    rows = conn.execute(
        "SELECT rowid FROM t WHERE embedding MATCH ? ORDER BY distance LIMIT 7", (blob(q),)
    ).fetchall()
    assert [r[0] for r in rows] == brute_ids(data, ids, q, 7, "l2")


def test_limit_without_order_by(small, rng):
    conn, data, ids = small
    q = rng.standard_normal(8).astype(np.float32)
    rows = conn.execute("SELECT rowid FROM t WHERE embedding MATCH ? LIMIT 5", (blob(q),)).fetchall()
    assert [r[0] for r in rows] == brute_ids(data, ids, q, 5, "l2")


def test_limit_offset(small, rng):
    conn, data, ids = small
    q = rng.standard_normal(8).astype(np.float32)
    truth = brute_ids(data, ids, q, 30, "l2")
    for off in (0, 1, 5, 20, 29, 30, 50):
        rows = conn.execute(
            "SELECT rowid FROM t WHERE embedding MATCH ? ORDER BY distance LIMIT 10 OFFSET ?", (blob(q), off)
        ).fetchall()
        assert [r[0] for r in rows] == brute_ids(data, ids, q, off + 10, "l2")[off:], off


def test_k_and_smaller_limit(small, rng):
    conn, data, ids = small
    q = rng.standard_normal(8).astype(np.float32)
    rows = conn.execute(
        "SELECT rowid FROM t WHERE embedding MATCH ? AND k = 20 ORDER BY distance LIMIT 3", (blob(q),)
    ).fetchall()
    assert [r[0] for r in rows] == brute_ids(data, ids, q, 3, "l2")


def test_k_and_larger_limit(small, rng):
    conn, data, ids = small
    q = rng.standard_normal(8).astype(np.float32)
    rows = conn.execute("SELECT rowid FROM t WHERE embedding MATCH ? AND k = 4 LIMIT 100", (blob(q),)).fetchall()
    assert [r[0] for r in rows] == brute_ids(data, ids, q, 4, "l2")


def test_order_by_distance_desc(small, rng):
    conn, data, ids = small
    q = rng.standard_normal(8).astype(np.float32)
    rows = conn.execute(
        "SELECT rowid, distance FROM t WHERE embedding MATCH ? AND k = 10 ORDER BY distance DESC", (blob(q),)
    ).fetchall()
    assert [r[0] for r in rows] == brute_ids(data, ids, q, 10, "l2")[::-1]


def test_order_by_other_column(small, rng):
    conn, data, ids = small
    q = rng.standard_normal(8).astype(np.float32)
    rows = conn.execute(
        "SELECT rowid FROM t WHERE embedding MATCH ? AND k = 10 ORDER BY rowid", (blob(q),)
    ).fetchall()
    assert [r[0] for r in rows] == sorted(brute_ids(data, ids, q, 10, "l2"))


def test_select_metadata_and_embedding(small, rng):
    conn, data, ids = small
    q = data[41]
    rid, title, year, emb, dist = conn.execute(
        "SELECT rowid, title, year, embedding, distance FROM t WHERE embedding MATCH ? AND k = 1", (blob(q),)
    ).fetchone()
    assert (rid, title, year, dist) == (42, "doc42", 2000 + 41 % 25, 0.0)
    assert emb == blob(q)


def test_full_scan_and_rowid_lookup(small):
    conn, data, ids = small
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 200
    assert conn.execute("SELECT title FROM t WHERE rowid = 17").fetchone()[0] == "doc17"
    assert conn.execute("SELECT title FROM t WHERE rowid = 9999").fetchone() is None
    assert conn.execute("SELECT distance FROM t WHERE rowid = 17").fetchone()[0] is None
    assert [r[0] for r in conn.execute("SELECT rowid FROM t LIMIT 3")] == [1, 2, 3]


def test_join_queries_table(small, rng):
    conn, data, ids = small
    qs = rng.standard_normal((4, 8)).astype(np.float32)
    conn.execute("CREATE TABLE q(id INTEGER PRIMARY KEY, vec BLOB)")
    conn.executemany("INSERT INTO q VALUES (?, ?)", [(i, blob(v)) for i, v in enumerate(qs)])
    rows = conn.execute(
        "SELECT q.id, d.rowid FROM q JOIN t d ON d.embedding MATCH q.vec AND d.k = 3 ORDER BY q.id, d.distance"
    ).fetchall()
    for i, q in enumerate(qs):
        assert [r[1] for r in rows if r[0] == i] == brute_ids(data, ids, q, 3, "l2")


# ---------------------------------------------------------------- edge cases


def test_empty_table(conn):
    create(conn, "t", 4)
    assert knn(conn, "t", [1, 2, 3, 4], 10) == []
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 0
    assert knn(conn, "t", [1, 2, 3, 4], 10, ef=0) == []
    inf = info(conn, "t")
    assert inf["rows"] == 0 and inf["dim"] == 4


def test_table_emptied_by_delete(small, rng):
    conn, data, ids = small
    conn.execute("DELETE FROM t")
    assert knn(conn, "t", rng.standard_normal(8), 5) == []
    check_consistent(conn, "t")


def test_k_larger_than_table(small, rng):
    conn, data, ids = small
    q = rng.standard_normal(8).astype(np.float32)
    rows = knn(conn, "t", q, 1000)
    assert [r[0] for r in rows] == brute_ids(data, ids, q, 200, "l2")


def test_k_zero_returns_nothing(small):
    conn, data, ids = small
    assert knn(conn, "t", data[0], 0) == []


def test_single_row(conn):
    create(conn, "t", 2)
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (5, '[1, 1]')")
    assert knn(conn, "t", [0, 0], 3) == [(5, pytest.approx(math.sqrt(2)))]


def test_auto_rowid_in_transaction(conn):
    create(conn, "t", 2)
    conn.execute("BEGIN")
    r1 = conn.execute("INSERT INTO t(embedding) VALUES ('[1, 1]')").lastrowid
    r2 = conn.execute("INSERT INTO t(embedding) VALUES ('[2, 2]')").lastrowid
    conn.execute("COMMIT")
    assert (r1, r2) == (1, 2)
    assert knn_ids(conn, "t", [2, 2], 1) == [2]


def test_auto_rowid_autocommit(conn):
    create(conn, "t", 2)
    r1 = conn.execute("INSERT INTO t(embedding) VALUES ('[1, 1]')").lastrowid
    assert r1 == 1
    r2 = conn.execute("INSERT INTO t(rowid, embedding) VALUES (10, '[2, 2]')").lastrowid
    assert r2 == 10
    assert conn.execute("SELECT last_insert_rowid()").fetchone()[0] == 10


def test_duplicate_rowid_fails(conn):
    create(conn, "t", 2)
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1, '[1, 1]')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO t(rowid, embedding) VALUES (1, '[2, 2]')")
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1


def test_identical_vectors(conn):
    create(conn, "t", 3)
    conn.execute("BEGIN")
    conn.executemany("INSERT INTO t(rowid, embedding) VALUES (?, '[1, 2, 3]')", [(i,) for i in range(1, 51)])
    conn.execute("COMMIT")
    rows = knn(conn, "t", [1, 2, 3], 100)
    assert sorted(r[0] for r in rows) == list(range(1, 51))
    assert all(r[1] == 0 for r in rows)


# ---------------------------------------------------------------- updates and deletes


def test_update_vector(small):
    conn, data, ids = small
    far = np.full(8, 100.0, dtype=np.float32)
    conn.execute("UPDATE t SET embedding = ? WHERE rowid = 10", (blob(far),))
    assert knn_ids(conn, "t", far, 1) == [10]
    data2 = data.copy()
    data2[9] = far
    q = data[9]
    assert knn_ids(conn, "t", q, 10) == brute_ids(data2, ids, q, 10, "l2")
    assert conn.execute("SELECT title FROM t WHERE rowid = 10").fetchone()[0] == "doc10"
    check_consistent(conn, "t")


def test_update_metadata_only(small):
    conn, data, ids = small
    conn.execute("UPDATE t SET title = 'changed', year = 1999 WHERE rowid = 3")
    row = conn.execute(
        "SELECT rowid, title, year, embedding FROM t WHERE embedding MATCH ? AND k = 1", (blob(data[2]),)
    ).fetchone()
    assert row == (3, "changed", 1999, blob(data[2]))
    assert knn_ids(conn, "t", data[2], 5, where="year = 1999") == [3]
    check_consistent(conn, "t")


def test_update_same_vector_is_noop_for_graph(small):
    conn, data, ids = small
    gen = info(conn, "t")["gen"]
    conn.execute("UPDATE t SET embedding = ? WHERE rowid = 3", (blob(data[2]),))
    assert knn_ids(conn, "t", data[2], 1) == [3]
    assert info(conn, "t")["gen"] == gen


def test_update_with_json(small):
    conn, data, ids = small
    conn.execute("UPDATE t SET embedding = '[9,9,9,9,9,9,9,9]' WHERE rowid = 4")
    assert knn_ids(conn, "t", [9] * 8, 1) == [4]


def test_delete(small, rng):
    conn, data, ids = small
    gone = set(range(1, 201, 3))
    conn.execute("BEGIN")
    conn.executemany("DELETE FROM t WHERE rowid = ?", [(i,) for i in gone])
    conn.execute("COMMIT")
    keep = np.array([i not in gone for i in ids])
    for q in rng.standard_normal((10, 8)).astype(np.float32):
        got = knn_ids(conn, "t", q, 10)
        assert not set(got) & gone
        assert got == brute_ids(data[keep], ids[keep], q, 10, "l2")
    check_consistent(conn, "t")


def test_delete_with_where_on_metadata(small):
    conn, data, ids = small
    conn.execute("DELETE FROM t WHERE year < 2010")
    n = int(sum(1 for i in range(200) if 2000 + i % 25 >= 2010))
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == n
    rows = knn(conn, "t", data[0], 300)
    assert len(rows) == n
    check_consistent(conn, "t")


def test_delete_then_reinsert_same_rowid(small):
    conn, data, ids = small
    conn.execute("DELETE FROM t WHERE rowid = 5")
    assert 5 not in knn_ids(conn, "t", data[4], 3)
    conn.execute("INSERT INTO t(rowid, embedding, title) VALUES (5, ?, 'again')", (blob(data[4]),))
    assert knn(conn, "t", data[4], 1)[0] == (5, 0.0)
    check_consistent(conn, "t")


def test_rowid_change(small):
    conn, data, ids = small
    conn.execute("UPDATE t SET rowid = 5000 WHERE rowid = 7")
    rows = knn(conn, "t", data[6], 1)
    assert rows == [(5000, 0.0)]
    assert conn.execute("SELECT title FROM t WHERE rowid = 5000").fetchone()[0] == "doc7"
    assert conn.execute("SELECT count(*) FROM t WHERE rowid = 7").fetchone()[0] == 0
    check_consistent(conn, "t")


def test_rowid_change_and_vector_change(small):
    conn, data, ids = small
    far = np.full(8, -50.0, dtype=np.float32)
    conn.execute("UPDATE t SET rowid = 6000, embedding = ? WHERE rowid = 8", (blob(far),))
    assert knn_ids(conn, "t", far, 1) == [6000]
    assert 8 not in knn_ids(conn, "t", data[7], 5)
    check_consistent(conn, "t")


def test_many_deletes_trigger_compaction(conn, rng):
    data = rng.standard_normal((3000, 8)).astype(np.float32)
    create(conn, "t", 8)
    insert_many(conn, "t", data)
    conn.execute("BEGIN")
    conn.executemany("DELETE FROM t WHERE rowid = ?", [(i,) for i in range(1, 2501)])
    conn.execute("COMMIT")
    ids = np.arange(1, 3001)
    q = rng.standard_normal(8).astype(np.float32)
    assert knn_ids(conn, "t", q, 10) == brute_ids(data[2500:], ids[2500:], q, 10, "l2")
    inf = check_consistent(conn, "t")
    assert inf["rows"] == 500


# ---------------------------------------------------------------- errors


def test_wrong_dimension_insert(conn):
    create(conn, "t", 4)
    with pytest.raises(sqlite3.IntegrityError, match="dimensions"):
        conn.execute("INSERT INTO t(embedding) VALUES ('[1, 2, 3]')")
    with pytest.raises(sqlite3.IntegrityError, match="dimensions"):
        conn.execute("INSERT INTO t(embedding) VALUES (?)", (blob([1, 2, 3, 4, 5]),))
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 0


def test_wrong_dimension_query(conn):
    create(conn, "t", 4)
    conn.execute("INSERT INTO t(embedding) VALUES ('[1, 2, 3, 4]')")
    with pytest.raises(sqlite3.OperationalError, match="dimensions"):
        knn(conn, "t", [1, 2, 3], 1)


def test_wrong_dimension_update(conn):
    create(conn, "t", 4)
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1, '[1, 2, 3, 4]')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE t SET embedding = '[1]' WHERE rowid = 1")
    assert conn.execute("SELECT embedding FROM t WHERE rowid = 1").fetchone()[0] == blob([1, 2, 3, 4])


@pytest.mark.parametrize(
    "bad", ["", "[]", "[1, 2", "1, 2, 3", "[1, 2, 3,]", "[1, 'a', 3]", "[1 2 3]", "[1, 2, 3] x", "{}", "[nan, 1, 2]",
            "[1e999, 1, 2]", "[Infinity, 1, 2]"]
)
def test_bad_json(conn, bad):
    create(conn, "t", 3)
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("INSERT INTO t(embedding) VALUES (?)", (bad,))
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 0


@pytest.mark.parametrize("val", [math.nan, math.inf, -math.inf])
def test_non_finite_blob(conn, val):
    create(conn, "t", 3)
    with pytest.raises(sqlite3.IntegrityError, match="finite"):
        conn.execute("INSERT INTO t(embedding) VALUES (?)", (struct.pack("<3f", 1, val, 2),))
    conn.execute("INSERT INTO t(rowid, embedding) VALUES (1, '[1,2,3]')")
    with pytest.raises(sqlite3.OperationalError, match="finite"):
        conn.execute("SELECT rowid FROM t WHERE embedding MATCH ? AND k = 1", (struct.pack("<3f", 1, val, 2),)).fetchall()


@pytest.mark.parametrize("val", [None, 42, 1.5])
def test_bad_vector_types(conn, val):
    create(conn, "t", 3)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO t(embedding) VALUES (?)", (val,))


def test_bad_blob_size(conn):
    create(conn, "t", 3)
    with pytest.raises(sqlite3.IntegrityError, match="multiple of 4"):
        conn.execute("INSERT INTO t(embedding) VALUES (?)", (b"\x00" * 11,))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO t(embedding) VALUES (?)", (b"",))


def test_missing_k(small):
    conn, data, ids = small
    with pytest.raises(sqlite3.OperationalError, match="k = N"):
        conn.execute("SELECT rowid FROM t WHERE embedding MATCH ?", (blob(data[0]),)).fetchall()


def test_negative_ef(small):
    conn, data, ids = small
    with pytest.raises(sqlite3.OperationalError, match="ef"):
        knn(conn, "t", data[0], 5, ef=-1)


def test_null_query(small):
    conn, data, ids = small
    with pytest.raises(sqlite3.OperationalError, match="NULL"):
        conn.execute("SELECT rowid FROM t WHERE embedding MATCH NULL AND k = 3").fetchall()


def test_bad_query_json(small):
    conn, data, ids = small
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("SELECT rowid FROM t WHERE embedding MATCH '[1,2' AND k = 3").fetchall()


@pytest.mark.parametrize(
    "decl",
    [
        "title text",  # no vector column
        "a float[4], b float[4]",  # two vector columns
        "embedding float[0]",
        "embedding float[4], metric=hamming",
        "embedding float[4], quant=pq4",
        "embedding float[4], M=1",
        "embedding float[4], M=1000",
        "embedding float[6], quant=pq, pq_m=4",  # pq_m must divide dim
        "embedding float[4], bogus_option=3",
    ],
)
def test_bad_create(conn, decl):
    with pytest.raises(sqlite3.OperationalError):
        conn.execute(f"CREATE VIRTUAL TABLE bad USING veclite({decl})")
    assert conn.execute("SELECT count(*) FROM sqlite_master WHERE name LIKE 'bad%'").fetchone()[0] == 0


def test_unknown_command(small):
    conn, data, ids = small
    with pytest.raises(sqlite3.OperationalError, match="unknown command"):
        conn.execute("INSERT INTO t(t) VALUES ('explode')")


def test_shadow_tables_exist_and_drop(conn):
    create(conn, "t", 2, "cat text")
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"t", "t_data", "t_graph", "t_meta"} <= names
    conn.execute("DROP TABLE t")
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert not any(n.startswith("t_") or n == "t" for n in names), names


def test_rename_table(conn, rng):
    data = rng.standard_normal((20, 4)).astype(np.float32)
    create(conn, "t", 4)
    insert_many(conn, "t", data)
    conn.execute("ALTER TABLE t RENAME TO t2")
    assert knn_ids(conn, "t2", data[3], 1) == [4]
    conn.execute("INSERT INTO t2(rowid, embedding) VALUES (100, ?)", (blob(np.full(4, 7.0)),))
    assert knn_ids(conn, "t2", np.full(4, 7.0), 1) == [100]


# ---------------------------------------------------------------- functions


def test_veclite_distance(conn):
    a, b = [1.0, 0.0, 2.0], [0.0, 1.0, 2.0]
    ja, jb = json.dumps(a), json.dumps(b)
    assert conn.execute("SELECT veclite_distance(?, ?)", (ja, jb)).fetchone()[0] == pytest.approx(math.sqrt(2))
    assert conn.execute("SELECT veclite_distance(?, ?, 'l2')", (blob(a), blob(b))).fetchone()[0] == pytest.approx(
        math.sqrt(2)
    )
    assert conn.execute("SELECT veclite_distance(?, ?, 'cosine')", (ja, jb)).fetchone()[0] == pytest.approx(1 - 4 / 5)
    assert conn.execute("SELECT veclite_distance(?, ?, 'ip')", (ja, jb)).fetchone()[0] == pytest.approx(-4)
    assert conn.execute("SELECT veclite_distance(NULL, ?)", (ja,)).fetchone()[0] is None
    with pytest.raises(sqlite3.OperationalError, match="different dimensions"):
        conn.execute("SELECT veclite_distance('[1,2]', '[1,2,3]')").fetchone()
    with pytest.raises(sqlite3.OperationalError, match="metric"):
        conn.execute("SELECT veclite_distance('[1,2]', '[1,2]', 'manhattan')").fetchone()


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip"])
def test_veclite_distance_matches_table_distance(conn, rng, metric):
    data = rng.standard_normal((100, 12)).astype(np.float32)
    create(conn, "t", 12, f"metric={metric}")
    insert_many(conn, "t", data)
    q = rng.standard_normal(12).astype(np.float32)
    for rid, d in knn(conn, "t", q, 10):
        fd = conn.execute("SELECT veclite_distance(?, ?, ?)", (blob(data[rid - 1]), blob(q), metric)).fetchone()[0]
        assert fd == pytest.approx(d, rel=1e-5, abs=1e-5)


def test_normalize(conn):
    b = conn.execute("SELECT veclite_normalize('[3, 4]')").fetchone()[0]
    assert np.allclose(unblob(b), [0.6, 0.8])


def test_to_from_json_roundtrip(conn, rng):
    v = rng.standard_normal(64).astype(np.float32)
    j = conn.execute("SELECT veclite_to_json(?)", (blob(v),)).fetchone()[0]
    assert np.array_equal(np.array(json.loads(j), dtype=np.float32), v)
    b = conn.execute("SELECT veclite_from_json(veclite_to_json(?))", (blob(v),)).fetchone()[0]
    assert b == blob(v)
    assert conn.execute("SELECT veclite_to_json('[1, 2.5]')").fetchone()[0] == "[1,2.5]"
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("SELECT veclite_from_json('nope')").fetchone()
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("SELECT veclite_from_json(NULL)").fetchone()


def test_veclite_info(small):
    conn, data, ids = small
    inf = info(conn, "t")
    assert inf["rows"] == 200
    assert inf["dim"] == 8
    assert inf["metric"] == "l2"
    assert inf["quant"] == "none"
    assert inf["node_count"] == 200
    assert inf.get("deleted", 0) == 0
    assert inf["M"] == 16
    assert "quantizer" not in inf
    with pytest.raises(sqlite3.OperationalError, match="not a veclite table"):
        conn.execute("SELECT veclite_info('nope')").fetchone()
    assert conn.execute("SELECT veclite_info(NULL)").fetchone()[0] is None


def test_rebuild_command(small, rng):
    conn, data, ids = small
    conn.execute("DELETE FROM t WHERE rowid <= 50")
    before = info(conn, "t")
    conn.execute("INSERT INTO t(t) VALUES ('rebuild')")
    after = check_consistent(conn, "t")
    assert after["node_count"] == 150 and after.get("deleted", 0) == 0
    assert after["gen"] > before["gen"]
    q = rng.standard_normal(8).astype(np.float32)
    assert knn_ids(conn, "t", q, 10) == brute_ids(data[50:], ids[50:], q, 10, "l2")


def test_rebuild_in_transaction_rolled_back(small, rng):
    conn, data, ids = small
    conn.execute("DELETE FROM t WHERE rowid <= 50")
    before = info(conn, "t")
    conn.execute("BEGIN")
    conn.execute("INSERT INTO t(t) VALUES ('rebuild')")
    conn.execute("ROLLBACK")
    assert info(conn, "t") == before
    q = rng.standard_normal(8).astype(np.float32)
    assert knn_ids(conn, "t", q, 10) == brute_ids(data[50:], ids[50:], q, 10, "l2")
    check_consistent(conn, "t")


def test_rebuild_must_be_insert(small):
    conn, data, ids = small
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("UPDATE t SET t = 'rebuild' WHERE rowid = 1")


# ---------------------------------------------------------------- conflict clauses


def test_update_rowid_to_existing_fails_cleanly(small):
    conn, data, ids = small
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE t SET rowid = 2 WHERE rowid = 1")
    assert knn(conn, "t", data[0], 1) == [(1, 0.0)]
    assert knn(conn, "t", data[1], 1) == [(2, 0.0)]
    check_consistent(conn, "t")


def test_insert_or_replace(small):
    conn, data, ids = small
    far = np.full(8, 42.0, dtype=np.float32)
    conn.execute("INSERT OR REPLACE INTO t(rowid, embedding, title) VALUES (1, ?, 'replaced')", (blob(far),))
    assert knn(conn, "t", far, 1) == [(1, 0.0)]
    assert conn.execute("SELECT title FROM t WHERE rowid = 1").fetchone()[0] == "replaced"
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 200


def test_insert_or_ignore(small):
    conn, data, ids = small
    conn.execute("INSERT OR IGNORE INTO t(rowid, embedding) VALUES (1, ?)", (blob(np.zeros(8)),))
    assert conn.execute("SELECT embedding FROM t WHERE rowid = 1").fetchone()[0] == blob(data[0])


def test_cosine_zero_vector_is_accepted(conn):
    create(conn, "z", 3, "metric=cosine")
    conn.execute("INSERT INTO z(rowid, embedding) VALUES (1, '[0, 0, 0]'), (2, '[1, 0, 0]')")
    rows = knn(conn, "z", [1, 0, 0], 2)
    assert rows[0] == (2, pytest.approx(0.0, abs=1e-6))
    assert all(math.isfinite(r[1]) for r in rows)
