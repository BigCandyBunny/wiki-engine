"""Canonical page naming: title -> kebab-case slug, and Obsidian wikilinks.

Pages are filed by slug (matching the hub's kebab-case convention); links use
`[[slug|Title]]` so Obsidian resolves them to the file while showing the title.
"""
from __future__ import annotations

import re

_NON_WORD = re.compile(r"[^a-z0-9]+")


def slug(name: str) -> str:
    return _NON_WORD.sub("-", name.lower()).strip("-")


def wikilink(name: str) -> str:
    return f"[[{slug(name)}|{name}]]"
