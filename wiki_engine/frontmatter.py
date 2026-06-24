"""Parse and render Obsidian/YAML frontmatter.

A wiki page is `---\\n<yaml>\\n---\\n<body>`. Pure string<->dict, no IO.
"""
from __future__ import annotations

import yaml

_DELIM = "---"


def parse(text: str) -> tuple[dict, str]:
    """Split frontmatter from body. No frontmatter -> ({}, text)."""
    if not text.startswith(_DELIM + "\n"):
        return {}, text
    rest = text[len(_DELIM) + 1:]
    end = rest.find("\n" + _DELIM + "\n")
    if end == -1:
        return {}, text
    raw_yaml = rest[:end]
    body = rest[end + len("\n" + _DELIM + "\n"):]
    meta = yaml.safe_load(raw_yaml) or {}
    if not isinstance(meta, dict):
        return {}, text
    return meta, body


def render(meta: dict, body: str) -> str:
    """Serialize meta as a YAML frontmatter block followed by body."""
    block = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).rstrip("\n")
    return f"{_DELIM}\n{block}\n{_DELIM}\n{body}"
