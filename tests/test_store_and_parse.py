import numpy as np

from wiki_engine.store import top_k_cosine, VectorStore
from wiki_engine.ollama_client import _parse_json


def test_top_k_cosine_ranks_by_direction_not_magnitude():
    query = np.array([1.0, 0.0])
    matrix = np.array([
        [10.0, 0.0],   # 0: same direction (long) -> best
        [0.0, 5.0],    # 1: orthogonal -> worst
        [1.0, 1.0],    # 2: 45 deg -> middle
    ])
    ranked = top_k_cosine(query, matrix, k=3)
    assert [i for i, _ in ranked] == [0, 2, 1]
    assert ranked[0][1] > 0.99


def test_top_k_cosine_empty_matrix():
    assert top_k_cosine(np.array([1.0]), np.empty((0, 1)), k=3) == []


def test_parse_json_strips_qwen_think_block():
    raw = '<think>let me reason about this</think>\n{"entities": ["A", "B"]}'
    assert _parse_json(raw) == {"entities": ["A", "B"]}


def test_parse_json_extracts_embedded_object():
    raw = 'Here is the result: {"ok": true} hope that helps'
    assert _parse_json(raw) == {"ok": True}


def test_store_get_returns_stored_vector_and_all_vectors(tmp_path):
    store = VectorStore(str(tmp_path / "idx" / "v.db"))
    store.upsert("Alpha", [1.0, 0.0, 0.0])
    store.upsert("Beta", [0.0, 1.0, 0.0])

    assert list(store.get("Alpha")) == [1.0, 0.0, 0.0]
    assert store.get("Missing") is None

    names, matrix = store.all_vectors()
    assert sorted(names) == ["Alpha", "Beta"]
    assert matrix.shape == (2, 3)
    store.close()


def test_record_roundtrip_and_source_ledger(tmp_path):
    store = VectorStore(str(tmp_path / "idx" / "v.db"))
    store.upsert_record("Alpha", [1.0, 0.0], "a summary", ["llms"], ["raw/x.md"], True)

    rec = store.get_record("Alpha")
    assert rec["summary"] == "a summary"
    assert rec["tags"] == ["llms"]
    assert rec["sources"] == ["raw/x.md"]
    assert rec["central"] is True
    assert list(rec["vec"]) == [1.0, 0.0]
    assert store.get_record("Missing") is None

    assert store.source_hash("raw/x.md") is None
    store.set_source_hash("raw/x.md", "deadbeef")
    assert store.source_hash("raw/x.md") == "deadbeef"
    store.set_source_hash("raw/x.md", "newsha")     # upsert overwrites
    assert store.source_hash("raw/x.md") == "newsha"
    store.close()
