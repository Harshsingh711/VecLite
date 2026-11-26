"""VecLiteVectorStore (LangChain integration)."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

pytest.importorskip("langchain_core")

from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402

from veclite.langchain import VecLiteVectorStore, _matches  # noqa: E402

DIM = 32


@pytest.fixture
def emb():
    return DeterministicFakeEmbedding(size=DIM)


TEXTS = [f"document number {i}" for i in range(300)]
METAS = [
    {
        "year": 2000 + i % 25,
        "source": ["news", "blog", "paper"][i % 3],
        "lang": "日本語" if i % 7 == 0 else "en",
        "score": (i % 10) / 10,
        "tags": ["a", "b"] if i % 2 else ["c"],
        **({"opt": i} if i % 4 == 0 else {}),
    }
    for i in range(300)
]


@pytest.fixture
def store(emb):
    return VecLiteVectorStore.from_texts(
        TEXTS, emb, metadatas=METAS, ids=[f"id{i}" for i in range(300)],
        metadata_columns={"year": "integer", "source": "text"},
    )


def brute(emb, query, mask=None, k=4):
    q = np.array(emb.embed_query(query), dtype=np.float64)
    m = np.array(emb.embed_documents(TEXTS), dtype=np.float64)
    m = m / np.linalg.norm(m, axis=1, keepdims=True)
    d = 1 - m @ (q / np.linalg.norm(q))
    idx = [i for i in np.argsort(d) if mask is None or mask[i]]
    return [f"id{i}" for i in idx[:k]], d


def test_add_and_search(store, emb):
    docs = store.similarity_search("document number 42", k=1)
    assert docs[0].page_content == "document number 42"
    assert docs[0].id == "id42"
    assert docs[0].metadata == METAS[42]


def test_search_matches_brute_force(store, emb):
    for qtext in ["hello", "document number 7", "something else"]:
        expected, d = brute(emb, qtext, k=5)
        got = store.similarity_search_with_score(qtext, k=5, ef=0)
        assert [doc.id for doc, _ in got] == expected
        for doc, score in got:
            assert score == pytest.approx(d[int(doc.id[2:])], abs=1e-5)


def test_similarity_search_by_vector(store, emb):
    v = emb.embed_query("document number 9")
    assert store.similarity_search_by_vector(v, k=1)[0].id == "id9"


def test_relevance_scores(store):
    res = store.similarity_search_with_relevance_scores("document number 3", k=3)
    assert res[0][0].id == "id3"
    assert res[0][1] == pytest.approx(1.0, abs=1e-5)
    assert all(-1.0 <= s <= 1.0 for _, s in res)


@pytest.mark.parametrize(
    "flt,pred",
    [
        ({"year": 2010}, lambda m: m["year"] == 2010),
        ({"year": {"$gte": 2020}}, lambda m: m["year"] >= 2020),
        ({"year": {"$gt": 2020, "$lte": 2022}}, lambda m: 2020 < m["year"] <= 2022),
        ({"year": {"$lt": 2003}}, lambda m: m["year"] < 2003),
        ({"year": {"$ne": 2005}}, lambda m: m["year"] != 2005),
        ({"source": "news"}, lambda m: m["source"] == "news"),
        ({"year": {"$gte": 2020}, "source": "news"}, lambda m: m["year"] >= 2020 and m["source"] == "news"),
        ({"source": {"$in": ["news", "paper"]}}, lambda m: m["source"] in ("news", "paper")),
        ({"source": {"$nin": ["news"]}}, lambda m: m["source"] != "news"),
        ({"lang": "日本語"}, lambda m: m["lang"] == "日本語"),  # JSON-only field
        ({"score": {"$gte": 0.5}, "source": "blog"}, lambda m: m["score"] >= 0.5 and m["source"] == "blog"),
        ({"opt": {"$exists": True}}, lambda m: "opt" in m),
        ({"opt": {"$exists": False}}, lambda m: "opt" not in m),
        ({"opt": {"$ne": 0}}, lambda m: m.get("opt") is not None and m["opt"] != 0),
        ({"$or": [{"year": 2001}, {"lang": "日本語"}]}, lambda m: m["year"] == 2001 or m["lang"] == "日本語"),
        ({"$and": [{"year": {"$gte": 2010}}, {"source": {"$in": ["blog"]}}]},
         lambda m: m["year"] >= 2010 and m["source"] == "blog"),
        ({"$not": {"source": "news"}}, lambda m: m["source"] != "news"),
        ({"year": 1900}, lambda m: False),
    ],
)
def test_metadata_filters(store, emb, flt, pred):
    mask = [pred(m) for m in METAS]
    for qtext in ["query one", "document number 150"]:
        expected, _ = brute(emb, qtext, mask, k=6)
        got = store.similarity_search(qtext, k=6, filter=flt, ef=0)
        assert [d.id for d in got] == expected, flt
        assert all(pred(d.metadata) for d in got)
        # approximate search returns only matching docs too
        got = store.similarity_search(qtext, k=6, filter=flt)
        assert all(pred(d.metadata) for d in got)
        assert len(got) == len(expected)


def test_filter_pushdown_uses_columns(store):
    cols = [r[1] for r in store.connection.execute("PRAGMA table_info(langchain_data)")]
    assert {"year", "source", "lc_id", "lc_text", "lc_meta"} <= set(cols)
    row = store.connection.execute("SELECT year, source FROM langchain_data WHERE lc_id = 'id5'").fetchone()
    assert row == (2005, "paper")


def test_invalid_filters(store):
    with pytest.raises(ValueError):
        store.similarity_search("x", filter={"year": {"$regex": "x"}})
    with pytest.raises(ValueError):
        store.similarity_search("x", filter={"$xor": []})
    with pytest.raises(ValueError):
        store.similarity_search("x", filter={"source": {"$in": "news"}})


def test_get_by_ids(store):
    docs = store.get_by_ids(["id3", "missing", "id1"])
    assert [d.id for d in docs] == ["id3", "id1"]
    assert docs[0].metadata == METAS[3] and docs[0].page_content == TEXTS[3]
    assert store.get_by_ids([]) == []


def test_delete(store):
    assert store.delete(["id42", "id43", "nope"])
    assert store.get_by_ids(["id42", "id43", "id44"])[0].id == "id44"
    assert "id42" not in [d.id for d in store.similarity_search("document number 42", k=10)]
    assert len(store) == 298
    store.delete()
    assert len(store) == 0
    assert store.similarity_search("anything") == []


def test_upsert_same_id(store, emb):
    store.add_texts(["replacement text"], metadatas=[{"year": 1999, "source": "x"}], ids=["id7"])
    assert len(store) == 300
    doc = store.get_by_ids(["id7"])[0]
    assert doc.page_content == "replacement text" and doc.metadata["year"] == 1999
    assert store.similarity_search("replacement text", k=1, filter={"year": 1999})[0].id == "id7"


def test_add_documents_generates_ids(emb):
    s = VecLiteVectorStore(emb)
    ids = s.add_documents([Document(page_content="a"), Document(page_content="b", metadata={"x": 1})])
    assert len(ids) == 2 and len(set(ids)) == 2
    assert s.get_by_ids(ids)[1].metadata == {"x": 1}
    assert s.add_texts([]) == []


def test_add_documents_with_ids(emb):
    s = VecLiteVectorStore(emb)
    s.add_documents([Document(page_content="a", id="A"), Document(page_content="b", id="B")])
    assert {d.id for d in s.get_by_ids(["A", "B"])} == {"A", "B"}


def test_empty_store(emb):
    s = VecLiteVectorStore(emb)
    assert s.similarity_search("x") == []
    assert s.get_by_ids(["x"]) == []
    assert s.delete(["x"])
    assert len(s) == 0


def test_persistence_and_reflection(emb, tmp_path):
    path = str(tmp_path / "lc.db")
    s = VecLiteVectorStore.from_texts(TEXTS[:50], emb, metadatas=METAS[:50], connection=path, table="notes",
                                      metadata_columns=["year"], metric="l2")
    s.connection.close()
    s2 = VecLiteVectorStore(emb, connection=path, table="notes")  # columns and metric read from the table
    assert s2.metadata_columns == {"year": ""}
    assert s2.metric == "l2" and s2.dim == DIM
    assert len(s2) == 50
    got = s2.similarity_search("document number 3", k=1, filter={"year": 2003})
    assert got[0].page_content == "document number 3"
    s2.add_texts(["more"], metadatas=[{"year": 3000}])
    assert s2.similarity_search("more", k=1, filter={"year": {"$gt": 2999}})[0].page_content == "more"


def test_existing_connection_and_options(emb):
    conn = sqlite3.connect(":memory:")
    s = VecLiteVectorStore(emb, connection=conn, table="docs", metric="ip",
                           table_options={"M": 8, "ef_construction": 64, "quant": "sq8", "train_size": 256})
    s.add_texts(TEXTS, metadatas=METAS)
    info = conn.execute("SELECT veclite_info('docs')").fetchone()[0]
    assert '"M":8' in info and '"quant":"sq8"' in info and '"quantized":1' in info
    assert s.similarity_search("document number 5", k=1)[0].page_content == "document number 5"


def test_invalid_configuration(emb):
    with pytest.raises(ValueError):
        VecLiteVectorStore(emb, table="bad name")
    with pytest.raises(ValueError):
        VecLiteVectorStore(emb, metadata_columns=["lc_id"])
    with pytest.raises(ValueError):
        VecLiteVectorStore(emb, metadata_columns={"x": "varchar(10)"})
    with pytest.raises(ValueError):
        VecLiteVectorStore(emb, metric="hamming")
    s = VecLiteVectorStore(emb, table_options={"M": "8); DROP TABLE x; --"})
    with pytest.raises(ValueError):
        s.add_texts(["x"])


def test_mmr(store):
    docs = store.max_marginal_relevance_search("document number 10", k=3, fetch_k=20)
    assert len(docs) == 3 and docs[0].id == "id10"
    assert len({d.id for d in docs}) == 3
    docs = store.max_marginal_relevance_search("document number 10", k=3, filter={"source": "paper"})
    assert all(d.metadata["source"] == "paper" for d in docs)


def test_as_retriever(store):
    r = store.as_retriever(search_kwargs={"k": 2, "filter": {"source": "news"}})
    docs = r.invoke("document number 30")
    assert len(docs) == 2 and all(d.metadata["source"] == "news" for d in docs)
    assert docs[0].id == "id30"


def test_matches_null_semantics():
    assert not _matches({}, {"a": {"$ne": 1}})
    assert not _matches({"a": None}, {"a": {"$nin": [1]}})
    assert _matches({}, {"a": {"$exists": False}})
    assert not _matches({"a": "x"}, {"a": {"$gt": 1}})  # incomparable types never match
