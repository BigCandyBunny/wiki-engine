"""Wikilink extraction and graph-integrity checks.

Every wiki page must link to >=2 distinct pages (no orphans). These helpers
back the link-enforcement and lint passes.
"""
from __future__ import annotations

import re

# [[Target]] or [[Target|alias]] — capture the target, ignore the alias.
_WIKILINK = re.compile(r"\[\[([^\[\]|]+?)(?:\|[^\[\]]*)?\]\]")

# Relation bullet: "- [[slug|Title]] — **predicate** — statement"
_REL_PREDICATE = re.compile(r"^- \[\[[^\]]+\]\] — \*\*([a-z][a-z0-9-]*)\*\*", re.M)


def extract_wikilinks(text: str) -> list[str]:
    """Targets in first-seen order, de-duplicated."""
    seen: dict[str, None] = {}
    for m in _WIKILINK.finditer(text):
        seen.setdefault(m.group(1).strip(), None)
    return list(seen)


def link_count(text: str) -> int:
    """Raw number of wikilink occurrences (not de-duplicated)."""
    return len(_WIKILINK.findall(text))


def has_min_links(text: str, minimum: int = 2) -> bool:
    """True if the page links to at least `minimum` DISTINCT targets."""
    return len(extract_wikilinks(text)) >= minimum


def find_orphans(pages: dict[str, str]) -> list[str]:
    """Pages with no inbound links from any other page."""
    inbound: set[str] = set()
    for name, text in pages.items():
        for target in extract_wikilinks(text):
            if target != name:
                inbound.add(target)
    return [name for name in pages if name not in inbound]


def extract_relation_predicates(text: str) -> list[str]:
    """Predicates used in `## Related` bullets, in order of appearance."""
    return _REL_PREDICATE.findall(text)


def find_broken_links(pages: dict[str, str]) -> list[tuple[str, str]]:
    """(page, target) pairs whose target has no corresponding page."""
    names = set(pages)
    broken: list[tuple[str, str]] = []
    for name, text in pages.items():
        for target in extract_wikilinks(text):
            if target not in names:
                broken.append((name, target))
    return broken
