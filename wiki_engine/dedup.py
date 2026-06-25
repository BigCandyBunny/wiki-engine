"""In-memory near-neighbour index used during pass 1 for entity dedup.

Why not store.nearest(): that reloads the whole table and rebuilds the matrix on
every call — O(corpus) per new entity, i.e. O(n^2) DB I/O across a cold build.
This index is built ONCE from the store at run start and appended in memory, so
each lookup is a single vectorized matmul against a preallocated, pre-normalized
buffer (amortized O(1) add, O(n) query — the same cheap cosine recall the rest
of the engine relies on). The expensive axis, the LLM same-entity confirmation,
stays O(near-duplicates) because it only fires when cosine clears the threshold.
"""
from __future__ import annotations

import numpy as np

_INIT_CAP = 16


def _unit(vec) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


class DedupIndex:
    def __init__(self):
        self.names: list[str] = []
        self._buf: np.ndarray | None = None
        self._n = 0

    @classmethod
    def from_store(cls, store) -> "DedupIndex":
        """Seed from all persisted entity vectors so a new run/batch dedups
        against everything compiled so far."""
        idx = cls()
        names, matrix = store.all_vectors()
        for name, vec in zip(names, matrix):
            idx.add(name, vec)
        return idx

    def add(self, name: str, vec) -> None:
        v = _unit(vec)
        if self._buf is None:
            self._buf = np.empty((_INIT_CAP, v.shape[0]), dtype=np.float32)
        if self._n == len(self._buf):           # grow: double capacity
            bigger = np.empty((len(self._buf) * 2, self._buf.shape[1]), dtype=np.float32)
            bigger[: self._n] = self._buf[: self._n]
            self._buf = bigger
        self._buf[self._n] = v
        self.names.append(name)
        self._n += 1

    def nearest(self, vec, exclude: str | None = None):
        """Return (name, cosine) of the most similar indexed entity, or None."""
        hits = self.nearest_k(vec, 1, exclude=exclude)
        return hits[0] if hits else None

    def nearest_k(self, vec, k: int, exclude: str | None = None):
        """Return up to k (name, cosine) pairs, most similar first. The embedder
        does not cleanly separate same-vs-related entities, so callers check
        several candidates (not just the top-1, which is often a related entity,
        not the true duplicate) behind an LLM same-entity gate."""
        if self._n == 0:
            return []
        q = _unit(vec)
        scores = self._buf[: self._n] @ q
        out = []
        for i in np.argsort(-scores):
            if exclude is not None and self.names[i] == exclude:
                continue
            out.append((self.names[i], float(scores[i])))
            if len(out) >= k:
                break
        return out
