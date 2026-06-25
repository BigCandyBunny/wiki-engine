"""Canonical page naming: title -> kebab-case slug, and Obsidian wikilinks.

Pages are filed by slug (matching the hub's kebab-case convention); links use
`[[slug|Title]]` so Obsidian resolves them to the file while showing the title.
"""
from __future__ import annotations

import re

_NON_WORD = re.compile(r"[^a-z0-9]+")
_WS = re.compile(r"\s+")


def slug(name: str) -> str:
    return _NON_WORD.sub("-", name.lower()).strip("-")


def canonical_key(name: str) -> str:
    """A normalized key for entity de-duplication, intentionally CONSERVATIVE:
    only collapse what is unambiguously the same entity — casing and whitespace.

    It does NOT strip parentheticals or punctuation, because those often carry
    the disambiguator: 'Model (training)' vs 'Model (inference)', 'C++' vs 'C#',
    'Python (language)' vs 'Python (snake)' must stay distinct. A false merge
    silently corrupts a page; a missed merge is harmless. The acronym↔expansion
    case ('RAG' vs 'Retrieval-Augmented Generation') can't be settled by string
    rules and is left to alias/embedding grounding (see design-notes §6b)."""
    return _WS.sub(" ", name.strip().lower())


def wikilink(name: str) -> str:
    return f"[[{slug(name)}|{name}]]"
