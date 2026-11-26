"""Search quality vs numpy brute force, for every metric and quantizer."""

from __future__ import annotations

import time

import numpy as np
import pytest

from vl_util import blob, brute_ids, check_consistent, connect, create, distances, info, insert_many, knn, recall

N, DIM, NQ, K = 20_000, 32, 50, 10


@pytest.fixture(scope="module")
def dataset():
    rng = np.random.default_rng(42)
    data = rng.standard_normal((N, DIM)).astype(np.float32)
    queries = rng.standard_normal((NQ, DIM)).astype(np.float32)
    return data, queries, np.arange(1, N + 1)


@pytest.fixture(scope="module", params=["l2", "cosine", "ip"])
def metric_table(request, dataset):
    data, queries, ids = dataset
    conn = connect(":memory:")
    create(conn, "t", DIM, f"metric={request.param}")
    t0 = time.perf_counter()
    insert_many(conn, "t", data)
    build = time.perf_counter() - t0
    print(f"[timing] build {request.param} {N}x{DIM}: {build:.2f}s")
    yield conn, request.param
    conn.close()


def test_recall_at_ef128(metric_table, dataset):
    conn, metric = metric_table
    data, queries, ids = dataset
    rs = []
    for q in queries:
        got = [r[0] for r in knn(conn, "t", q, K, ef=128)]
        assert len(got) == K
        rs.append(recall(got, brute_ids(data, ids, q, K, metric)))
    mean = float(np.mean(rs))
    print(f"[recall] {metric} ef=128 recall@10 = {mean:.4f}")
    assert mean >= 0.95


def test_exact_search_ef0(metric_table, dataset):
    conn, metric = metric_table
    data, queries, ids = dataset
    for q in queries[:20]:
        rows = knn(conn, "t", q, K, ef=0)
        assert [r[0] for r in rows] == brute_ids(data, ids, q, K, metric)
        d = distances(data, q, metric)
        for rid, dist in rows:
            assert dist == pytest.approx(d[rid - 1], rel=1e-4, abs=1e-4)


def test_default_ef_reasonable(metric_table, dataset):
    conn, metric = metric_table
    data, queries, ids = dataset
    rs = [recall([r[0] for r in knn(conn, "t", q, K)], brute_ids(data, ids, q, K, metric)) for q in queries]
    assert float(np.mean(rs)) >= 0.85


def test_higher_ef_not_worse(metric_table, dataset):
    conn, metric = metric_table
    data, queries, ids = dataset
    def mean_recall(ef):
        return float(np.mean([recall([r[0] for r in knn(conn, "t", q, K, ef=ef)], brute_ids(data, ids, q, K, metric))
                              for q in queries]))
    lo, hi = mean_recall(16), mean_recall(400)
    assert hi >= lo - 0.01
    assert hi >= 0.98


def test_self_query_finds_itself(metric_table, dataset):
    conn, metric = metric_table
    data, queries, ids = dataset
    if metric == "ip":
        pytest.skip("with inner product a vector is not necessarily its own nearest neighbor")
    hits = sum(knn(conn, "t", data[i], 1, ef=64)[0][0] == i + 1 for i in range(0, N, 400))
    assert hits >= 0.95 * len(range(0, N, 400))


# ---------------------------------------------------------------- quantization

QN, QDIM = 6_000, 32


@pytest.fixture(scope="module")
def qdata():
    rng = np.random.default_rng(7)
    return rng.standard_normal((QN, QDIM)).astype(np.float32), rng.standard_normal((40, QDIM)).astype(np.float32)


@pytest.mark.parametrize(
    "quant,opts,min_recall",
    [
        ("sq8", "quant=sq8, train_size=2000", 0.93),
        ("pq", "quant=pq, pq_m=8, train_size=2000", 0.85),
        ("pq", "quant=pq, train_size=2000, rerank=8", 0.93),  # default pq_m = dim/4
    ],
)
@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_quantized_recall_and_reload(tmp_path, qdata, quant, opts, min_recall, metric):
    data, queries = qdata
    ids = np.arange(1, QN + 1)
    path = str(tmp_path / "q.db")
    conn = connect(path)
    create(conn, "t", QDIM, f"metric={metric}, {opts}")
    insert_many(conn, "t", data)
    inf = check_consistent(conn, "t")
    assert inf["quantized"] == 1 and inf["quant"] == quant

    def measure(c):
        return float(np.mean([recall([r[0] for r in knn(c, "t", q, K, ef=128)], brute_ids(data, ids, q, K, metric))
                              for q in queries]))

    r1 = measure(conn)
    print(f"[recall] {quant} ({opts}) {metric}: {r1:.4f}")
    assert r1 >= min_recall
    # distances are re-ranked with exact float32 vectors
    q = queries[0]
    d = distances(data, q, metric)
    for rid, dist in knn(conn, "t", q, K, ef=128):
        assert dist == pytest.approx(d[rid - 1], rel=1e-4, abs=1e-4)
    first = [knn(conn, "t", q, K, ef=128) for q in queries[:10]]
    conn.close()

    # Reopen: the quantizer and graph are loaded from the file, not rebuilt.
    conn = connect(path)
    gen = info(conn, "t")["gen"]
    again = [knn(conn, "t", q, K, ef=128) for q in queries[:10]]
    assert [[r[0] for r in a] for a in again] == [[r[0] for r in f] for f in first]
    assert info(conn, "t")["gen"] == gen
    assert measure(conn) == pytest.approx(r1)

    # Inserts after reload use the stored quantizer.
    extra = np.random.default_rng(99).standard_normal((200, QDIM)).astype(np.float32)
    insert_many(conn, "t", extra, start_id=QN + 1)
    allv = np.vstack([data, extra])
    allid = np.arange(1, QN + 201)
    rs = [recall([r[0] for r in knn(conn, "t", q, K, ef=128)], brute_ids(allv, allid, q, K, metric)) for q in queries]
    assert float(np.mean(rs)) >= min_recall - 0.02
    check_consistent(conn, "t")

    # rebuild retrains and stays consistent
    conn.execute("INSERT INTO t(t) VALUES ('rebuild')")
    inf = check_consistent(conn, "t")
    assert inf["quantized"] == 1
    rs = [recall([r[0] for r in knn(conn, "t", q, K, ef=128)], brute_ids(allv, allid, q, K, metric)) for q in queries]
    assert float(np.mean(rs)) >= min_recall - 0.02
    conn.close()


def test_quantizer_not_trained_below_train_size(conn, rng):
    data = rng.standard_normal((500, 16)).astype(np.float32)
    create(conn, "t", 16, "quant=sq8, train_size=1000")
    insert_many(conn, "t", data)
    assert info(conn, "t")["quantized"] == 0
    q = rng.standard_normal(16).astype(np.float32)
    assert [r[0] for r in knn(conn, "t", q, 10)] == brute_ids(data, np.arange(1, 501), q, 10, "l2")
    more = rng.standard_normal((700, 16)).astype(np.float32)
    insert_many(conn, "t", more, start_id=501)
    assert info(conn, "t")["quantized"] == 1
    allv = np.vstack([data, more])
    got = [r[0] for r in knn(conn, "t", q, 10, ef=0)]
    assert got == brute_ids(allv, np.arange(1, 1201), q, 10, "l2")
