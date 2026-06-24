"""Local vector index: SQLite for persistence, numpy for cosine search.

Self-contained (no DB server) and fast to ~100k vectors via brute-force cosine.
Swap for pgvector later by reimplementing upsert/nearest against the same API.
"""
from __future__ import annotations

import json
import os
import sqlite3
import struct

import numpy as np

# Extra columns added to `entities` for incremental compile. Persisting the
# summary/tags/sources/central per entity lets a later run relate a NEW entity
# against EXISTING ones without re-reading their source files.
_RECORD_COLUMNS = (
    ("summary", "TEXT"),
    ("tags", "TEXT"),       # json list
    ("sources", "TEXT"),    # json list
    ("central", "INTEGER"),
)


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
        # Source ledger: raw path -> content sha256, for incremental skip.
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS sources (path TEXT PRIMARY KEY, sha TEXT NOT NULL)"
        )
        # Migrate older DBs: add record columns if absent.
        existing = {r[1] for r in self.conn.execute("PRAGMA table_info(entities)")}
        for col, typ in _RECORD_COLUMNS:
            if col not in existing:
                self.conn.execute(f"ALTER TABLE entities ADD COLUMN {col} {typ}")
        self.conn.commit()

    def upsert(self, name: str, vec: list[float]) -> None:
        self.conn.execute(
            "INSERT INTO entities(name, vec, dim) VALUES(?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET vec=excluded.vec, dim=excluded.dim",
            (name, _pack(vec), len(vec)),
        )
        self.conn.commit()

    def upsert_record(self, name, vec, summary, tags, sources, central) -> None:
        """Upsert an entity with its full record (vector + metadata)."""
        self.conn.execute(
            "INSERT INTO entities(name, vec, dim, summary, tags, sources, central) "
            "VALUES(?,?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET "
            "vec=excluded.vec, dim=excluded.dim, summary=excluded.summary, "
            "tags=excluded.tags, sources=excluded.sources, central=excluded.central",
            (name, _pack(vec), len(vec), summary,
             json.dumps(tags), json.dumps(sources), 1 if central else 0),
        )
        self.conn.commit()

    def get_record(self, name: str):
        """Return {vec, summary, tags, sources, central} for an entity, or None."""
        row = self.conn.execute(
            "SELECT vec, summary, tags, sources, central FROM entities WHERE name=?",
            (name,),
        ).fetchone()
        if row is None:
            return None
        return {
            "vec": _unpack(row[0]),
            "summary": row[1] or "",
            "tags": json.loads(row[2]) if row[2] else [],
            "sources": json.loads(row[3]) if row[3] else [],
            "central": bool(row[4]),
        }

    def source_hash(self, path: str):
        """Recorded sha256 for a raw source path, or None if never processed."""
        row = self.conn.execute(
            "SELECT sha FROM sources WHERE path=?", (path,)
        ).fetchone()
        return None if row is None else row[0]

    def set_source_hash(self, path: str, sha: str) -> None:
        self.conn.execute(
            "INSERT INTO sources(path, sha) VALUES(?,?) "
            "ON CONFLICT(path) DO UPDATE SET sha=excluded.sha",
            (path, sha),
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
