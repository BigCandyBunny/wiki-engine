"""Local vector index: SQLite for persistence, numpy for cosine search.

Self-contained (no DB server) and fast to ~100k vectors via brute-force cosine.
Swap for pgvector later by reimplementing upsert/nearest against the same API.
"""
from __future__ import annotations

import os
import sqlite3
import struct

import numpy as np


def _pack(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def top_k_cosine(query: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Return (row_index, score) of the k most cosine-similar rows. Pure."""
    if matrix.size == 0:
        return []
    q = query / (np.linalg.norm(query) + 1e-12)
    m = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
    scores = m @ q
    order = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in order]


class VectorStore:
    def __init__(self, db_path: str):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS entities ("
            " name TEXT PRIMARY KEY, vec BLOB NOT NULL, dim INTEGER NOT NULL)"
        )
        self.conn.commit()

    def upsert(self, name: str, vec: list[float]) -> None:
        self.conn.execute(
            "INSERT INTO entities(name, vec, dim) VALUES(?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET vec=excluded.vec, dim=excluded.dim",
            (name, _pack(vec), len(vec)),
        )
        self.conn.commit()

    def get(self, name: str):
        """Return the stored vector for an entity, or None."""
        row = self.conn.execute(
            "SELECT vec FROM entities WHERE name=?", (name,)
        ).fetchone()
        return None if row is None else _unpack(row[0])

    def all_vectors(self):
        """Load every (name, vector) once: returns (names, matrix). For reuse
        across many neighbour queries without re-reading the table each time."""
        rows = self.conn.execute("SELECT name, vec FROM entities").fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)
        names = [n for n, _ in rows]
        matrix = np.vstack([_unpack(v) for _, v in rows])
        return names, matrix

    def nearest(self, vec: list[float], k: int, exclude: str | None = None):
        rows = self.conn.execute("SELECT name, vec FROM entities").fetchall()
        rows = [(n, v) for n, v in rows if n != exclude]
        if not rows:
            return []
        names = [n for n, _ in rows]
        matrix = np.vstack([_unpack(v) for _, v in rows])
        ranked = top_k_cosine(np.asarray(vec, dtype=np.float32), matrix, k)
        return [(names[i], score) for i, score in ranked]

    def close(self) -> None:
        self.conn.close()
