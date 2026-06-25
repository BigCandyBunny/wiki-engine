"""In-memory near-neighbour index for entity dedup: vectorized cosine over a
growing set, nearest() returns the most similar prior entity (excluding self)."""
import numpy as np

from wiki_engine.dedup import DedupIndex


def test_nearest_returns_highest_cosine():
    idx = DedupIndex()
    idx.add("A", [1.0, 0.0])
    idx.add("B", [0.0, 1.0])
    idx.add("C", [0.9, 0.1])
    name, score = idx.nearest([1.0, 0.05])
    assert name == "A"          # closest by cosine
    assert 0.99 < score <= 1.0


def test_nearest_excludes_self():
    idx = DedupIndex()
    idx.add("A", [1.0, 0.0])
    idx.add("B", [0.95, 0.05])
    # querying A's own vector but excluding A returns the next best (B)
    name, _ = idx.nearest([1.0, 0.0], exclude="A")
    assert name == "B"


def test_empty_index_returns_none():
    assert DedupIndex().nearest([1.0, 0.0]) is None


def test_grows_past_initial_capacity():
    idx = DedupIndex()
    for i in range(50):                       # forces several buffer doublings
        v = np.zeros(3, dtype=np.float32); v[i % 3] = 1.0
        idx.add(f"E{i}", v)
    assert len(idx.names) == 50
    name, score = idx.nearest([0.0, 1.0, 0.0])
    assert score > 0.99                       # found an exact-axis match
