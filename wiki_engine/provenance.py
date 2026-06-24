"""Provenance helpers: content hashing and source footnotes.

Raw sources are immutable; we content-address them with sha256 and detect
drift on re-ingest. Synthesis pages cite sources with `^[raw/...]` footnotes.
"""
from __future__ import annotations

import hashlib


def content_sha256(text: str) -> str:
    """Hex sha256 of the source text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def footnote(raw_path: str) -> str:
    """Format an inline provenance footnote pointing at a raw source path."""
    return f"^[{raw_path}]"


def source_changed(text: str, recorded_hash: str) -> bool:
    """True if the source text no longer matches its recorded hash (drift)."""
    return content_sha256(text) != recorded_hash
