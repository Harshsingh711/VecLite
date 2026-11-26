"""Metadata filters during KNN search, checked against numpy brute force."""

from __future__ import annotations

import operator
import sqlite3

import numpy as np
import pytest

from vl_util import blob, brute_ids, connect, create, knn, recall

N, DIM, K = 20_000, 16, 10
CATS = ["news", "blog", "paper", "wiki"]

OPS = {
    "=": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


@pytest.fixture(scope="module")
def ftable():
    rng = np.random.default_rng(5)
    data = rng.standard_normal((N, DIM)).astype(np.float32)
    ids = np.arange(1, N + 1)
    bucket = np.arange(N) % 100
    year = 1990 + (np.arange(N) * 13) % 35
    score = np.round(rng.random(N), 3)
    cat = np.array([CATS[i % 4] for i in range(N)], dtype=object)
    # every 5th row has a NULL note
    note = np.array([None if i % 5 == 0 else f"n{i % 13}" for i in range(N)], dtype=object)
    conn = connect(":memory:")
    create(conn, "t", DIM, "bucket integer, year integer, score real, cat text, note text, uid integer, payload any")
    conn.execute("BEGIN")
    conn.executemany(
        "INSERT INTO t(rowid, embedding, bucket, year, score, cat, note, uid, payload) VALUES (?,?,?,?,?,?,?,?,?)",
        [
            (int(ids[i]), blob(data[i]), int(bucket[i]), int(year[i]), float(score[i]), cat[i], note[i], i * 3,
             (b"\x01\x02" if i % 2 else i))
            for i in range(N)
        ],
    )
    conn.execute("COMMIT")
    queries = rng.standard_normal((15, DIM)).astype(np.float32)
    cols = {"bucket": bucket, "year": year, "score": score, "cat": cat, "note": note, "uid": np.arange(N) * 3}
    yield conn, data, ids, cols, queries
    conn.close()


def truth(data, ids, mask, q, k=K):
    return brute_ids(data[mask], ids[mask], q, k, "l2")


def sql_mask(col: np.ndarray, op: str, val) -> np.ndarray:
    f = OPS[op]
    return np.array([v is not None and f(v, val) for v in col], dtype=bool)


@pytest.mark.parametrize("op", list(OPS))
@pytest.mark.parametrize(
    "col,val",
    [("year", 2005), ("score", 0.5), ("cat", "news"), ("bucket", 0), ("bucket", 99)],
)
def test_each_operator_exact(ftable, op, col, val):
    conn, data, ids, cols, queries = ftable
    mask = sql_mask(cols[col], op, val)
    for q in queries[:5]:
        got = [r[0] for r in knn(conn, "t", q, K, ef=0, where=f"{col} {op} ?", params=[val])]
        assert got == truth(data, ids, mask, q, K), (col, op, val)


@pytest.mark.parametrize("op", list(OPS))
def test_each_operator_graph_recall(ftable, op):
    conn, data, ids, cols, queries = ftable
    mask = sql_mask(cols["year"], op, 2005)
    rs = []
    for q in queries:
        got = [r[0] for r in knn(conn, "t", q, K, ef=128, where=f"year {op} ?", params=[2005])]
        assert all(mask[g - 1] for g in got)
        assert len(got) == min(K, int(mask.sum()))
        rs.append(recall(got, truth(data, ids, mask, q)))
    assert float(np.mean(rs)) >= 0.95, op


@pytest.mark.parametrize(
    "label,where,maskfn",
    [
        ("50%", "bucket < 50", lambda c: c["bucket"] < 50),
        ("10%", "bucket < 10", lambda c: c["bucket"] < 10),
        ("1%", "bucket = 7", lambda c: c["bucket"] == 7),
        ("single row", "uid = 3000", lambda c: c["uid"] == 3000),
        ("none", "uid = 1", lambda c: c["uid"] == 1),
    ],
)
def test_selectivity(ftable, label, where, maskfn):
    conn, data, ids, cols, queries = ftable
    mask = maskfn(cols)
    rs = []
    for q in queries:
        rows = knn(conn, "t", q, K, ef=128, where=where)
        got = [r[0] for r in rows]
        assert all(mask[g - 1] for g in got), label
        assert len(got) == min(K, int(mask.sum())), label
        assert [r[1] for r in rows] == sorted(r[1] for r in rows)
        rs.append(recall(got, truth(data, ids, mask, q)) if mask.any() else 1.0)
        # exact search agrees with numpy
        assert [r[0] for r in knn(conn, "t", q, K, ef=0, where=where)] == truth(data, ids, mask, q)
    print(f"[recall] filter {label}: {np.mean(rs):.4f}")
    assert float(np.mean(rs)) >= 0.95, label


def test_combined_filters(ftable):
    conn, data, ids, cols, queries = ftable
    mask = (cols["year"] >= 2000) & (cols["year"] <= 2010) & (cols["cat"] == "paper") & (cols["score"] > 0.25)
    for q in queries[:8]:
        got = [r[0] for r in knn(conn, "t", q, K, ef=0,
                                 where="year >= 2000 AND year <= 2010 AND cat = 'paper' AND score > 0.25")]
        assert got == truth(data, ids, mask, q)
        got = [r[0] for r in knn(conn, "t", q, K, ef=200,
                                 where="year >= 2000 AND year <= 2010 AND cat = 'paper' AND score > 0.25")]
        assert all(mask[g - 1] for g in got) and recall(got, truth(data, ids, mask, q)) >= 0.8


def test_between(ftable):
    conn, data, ids, cols, queries = ftable
    mask = (cols["year"] >= 2001) & (cols["year"] <= 2003)
    q = queries[0]
    got = [r[0] for r in knn(conn, "t", q, K, ef=0, where="year BETWEEN 2001 AND 2003")]
    assert got == truth(data, ids, mask, q)


def test_filter_with_limit_instead_of_k(ftable):
    conn, data, ids, cols, queries = ftable
    q = queries[1]
    rows = conn.execute(
        "SELECT rowid FROM t WHERE embedding MATCH ? AND cat = 'wiki' AND ef = 0 ORDER BY distance LIMIT 5",
        (blob(q),),
    ).fetchall()
    assert [r[0] for r in rows] == truth(data, ids, cols["cat"] == "wiki", q, 5)


def test_null_metadata_semantics(ftable):
    conn, data, ids, cols, queries = ftable
    note = cols["note"]
    q = queries[2]
    # = and != never match NULL (SQL semantics)
    eq = np.array([v == "n3" for v in note])
    ne = np.array([v is not None and v != "n3" for v in note])
    assert [r[0] for r in knn(conn, "t", q, K, ef=0, where="note = 'n3'")] == truth(data, ids, eq, q)
    got = [r[0] for r in knn(conn, "t", q, K, ef=0, where="note != 'n3'")]
    assert got == truth(data, ids, ne, q)
    assert all(note[g - 1] is not None for g in got)
    # comparing with NULL matches nothing
    assert knn(conn, "t", q, K, where="note = ?", params=[None]) == []
    assert knn(conn, "t", q, K, where="note > ?", params=[None]) == []


def test_is_null_is_post_filtered(ftable):
    """IS NULL is not pushed into the search: SQLite filters the k results, so fewer may come back."""
    conn, data, ids, cols, queries = ftable
    isnull = np.array([v is None for v in cols["note"]])
    for q in queries[:5]:
        got = [r[0] for r in knn(conn, "t", q, K, ef=0, where="note IS NULL")]
        assert all(isnull[g - 1] for g in got)
        top = brute_ids(data, ids, q, K, "l2")
        assert set(got) == {g for g in top if isnull[g - 1]}
        gotnn = [r[0] for r in knn(conn, "t", q, K, ef=0, where="note IS NOT NULL")]
        assert set(gotnn) == {g for g in top if not isnull[g - 1]}


def test_in_and_like_are_correct_subsets(ftable):
    conn, data, ids, cols, queries = ftable
    q = queries[3]
    rows = knn(conn, "t", q, K, ef=0, where="cat LIKE 'ne%'")
    assert all(cols["cat"][r[0] - 1] == "news" for r in rows)
    rows = knn(conn, "t", q, K, ef=0, where="cat IN ('news', 'blog')")
    got = [r[0] for r in rows]
    assert all(cols["cat"][g - 1] in ("news", "blog") for g in got)
    assert len(got) == len(set(got))


def test_in_filter_results_are_sorted_and_cover_top_k(ftable):
    """'col IN (...)' currently runs one search per value; the merged rows are sorted and contain the true top k."""
    conn, data, ids, cols, queries = ftable
    mask = np.isin(cols["cat"], ["news", "blog"])
    for q in queries[:5]:
        rows = conn.execute(
            "SELECT rowid, distance FROM t WHERE embedding MATCH ? AND k = 10 AND ef = 0 "
            "AND cat IN ('news', 'blog') ORDER BY distance",
            (blob(q),),
        ).fetchall()
        assert [r[1] for r in rows] == sorted(r[1] for r in rows)
        got = [r[0] for r in rows]
        assert got[:K] == truth(data, ids, mask, q)


def test_in_filter_returns_exactly_k(ftable):
    conn, data, ids, cols, queries = ftable
    rows = conn.execute(
        "SELECT rowid FROM t WHERE embedding MATCH ? AND k = 10 AND cat IN ('news', 'blog')", (blob(queries[0]),)
    ).fetchall()
    assert len(rows) == 10


def test_in_filter_with_limit(ftable):
    conn, data, ids, cols, queries = ftable
    rows = conn.execute(
        "SELECT rowid FROM t WHERE embedding MATCH ? AND cat IN ('news', 'blog') ORDER BY distance LIMIT 5",
        (blob(queries[0]),),
    ).fetchall()
    assert len(rows) == 5


def test_or_filter_subset(ftable):
    conn, data, ids, cols, queries = ftable
    q = queries[4]
    rows = knn(conn, "t", q, K, ef=0, where="(cat = 'news' OR year < 1995)")
    for r in rows:
        assert cols["cat"][r[0] - 1] == "news" or cols["year"][r[0] - 1] < 1995


def test_type_affinity_in_filter(ftable):
    conn, data, ids, cols, queries = ftable
    q = queries[5]
    a = [r[0] for r in knn(conn, "t", q, K, ef=0, where="year = ?", params=[2005])]
    b = [r[0] for r in knn(conn, "t", q, K, ef=0, where="year = ?", params=["2005"])]
    assert a == b and a


def test_filter_on_any_column(ftable):
    conn, data, ids, cols, queries = ftable
    q = queries[6]
    rows = knn(conn, "t", q, K, ef=0, where="payload = ?", params=[b"\x01\x02"])
    odd = np.arange(N) % 2 == 1
    assert [r[0] for r in rows] == truth(data, ids, odd, q)


def test_filter_with_metadata_update(conn, rng):
    data = rng.standard_normal((300, 4)).astype(np.float32)
    create(conn, "t", 4, "tag text")
    conn.execute("BEGIN")
    conn.executemany("INSERT INTO t(rowid, embedding, tag) VALUES (?, ?, 'a')", [(i + 1, blob(v)) for i, v in enumerate(data)])
    conn.execute("COMMIT")
    conn.execute("UPDATE t SET tag = 'b' WHERE rowid IN (10, 20, 30)")
    got = knn(conn, "t", data[0], 10, where="tag = 'b'")
    assert sorted(r[0] for r in got) == [10, 20, 30]
    conn.execute("UPDATE t SET tag = NULL WHERE rowid = 20")
    assert sorted(r[0] for r in knn(conn, "t", data[0], 10, where="tag = 'b'")) == [10, 30]
    assert 20 not in [r[0] for r in knn(conn, "t", data[19], 300, where="tag = 'a'")]


UNICODE = ["日本語", "émoji 🎉", "Ünïcödé", "ascii", "", "中文 text", "Ελληνικά", "🎉"]


def test_unicode_metadata(conn, rng):
    data = rng.standard_normal((400, 8)).astype(np.float32)
    create(conn, "t", 8, "label text")
    labels = [UNICODE[i % len(UNICODE)] for i in range(400)]
    conn.execute("BEGIN")
    conn.executemany("INSERT INTO t(rowid, embedding, label) VALUES (?, ?, ?)",
                     [(i + 1, blob(v), labels[i]) for i, v in enumerate(data)])
    conn.execute("COMMIT")
    ids = np.arange(1, 401)
    lab = np.array(labels, dtype=object)
    q = rng.standard_normal(8).astype(np.float32)
    for val in UNICODE:
        got = conn.execute(
            "SELECT rowid, label FROM t WHERE embedding MATCH ? AND k = 5 AND ef = 0 AND label = ?", (blob(q), val)
        ).fetchall()
        assert [r[0] for r in got] == brute_ids(data[lab == val], ids[lab == val], q, 5, "l2")
        assert all(r[1] == val for r in got)
    # text ordering follows the BINARY collation (UTF-8 byte order)
    mask = np.array([s.encode() > "ascii".encode() for s in labels])
    got = [r[0] for r in knn(conn, "t", q, 10, ef=0, where="label > 'ascii'")]
    assert got == brute_ids(data[mask], ids[mask], q, 10, "l2")
    # round trip of unicode values through the vtab
    assert conn.execute("SELECT label FROM t WHERE rowid = 2").fetchone()[0] == UNICODE[1]


def test_non_ascii_column_names_rejected_cleanly(conn):
    # Column names are restricted to ASCII identifiers; values may be any unicode text.
    with pytest.raises(sqlite3.OperationalError, match="invalid column name"):
        conn.execute('CREATE VIRTUAL TABLE tbl USING veclite(embedding float[2], "größe" integer)')
    conn.execute('CREATE VIRTUAL TABLE "Tbl_2" USING veclite(embedding float[2], "groesse" integer)')
    conn.execute("INSERT INTO Tbl_2(rowid, embedding, groesse) VALUES (1, '[1, 0]', 5)")
    conn.execute("INSERT INTO Tbl_2(rowid, embedding, groesse) VALUES (2, '[0, 1]', 6)")
    rows = conn.execute("SELECT rowid FROM Tbl_2 WHERE embedding MATCH '[1, 0]' AND k = 2 AND groesse > 5").fetchall()
    assert rows == [(2,)]
