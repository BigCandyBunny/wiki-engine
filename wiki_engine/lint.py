"""Lint pass: report graph-integrity and schema problems across the wiki.

Checks: orphan pages, broken wikilinks, missing/under-linked frontmatter,
unknown tags, oversized pages. Read-only — never mutates the vault.

Run:  python -m wiki_engine.lint
"""
from __future__ import annotations

import glob
import os

from . import config
from .frontmatter import parse
from .links import (
    find_orphans,
    find_broken_links,
    has_min_links,
    extract_relation_predicates,
)
from .schema import Schema

WIKI_DIRS = ("entities", "concepts", "comparisons", "queries")


def _page_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def collect_pages(vault: str) -> dict[str, str]:
    pages: dict[str, str] = {}
    for d in WIKI_DIRS:
        for p in glob.glob(os.path.join(vault, d, "**", "*.md"), recursive=True):
            with open(p, encoding="utf-8") as f:
                pages[_page_name(p)] = f.read()
    return pages


def run() -> int:
    cfg = config.load()
    with open(os.path.join(cfg.vault, "SCHEMA.md"), encoding="utf-8") as f:
        schema = Schema.from_schema_md(f.read())
    pages = collect_pages(cfg.vault)
    problems = 0

    for name in find_orphans(pages):
        print(f"ORPHAN        {name}: no inbound links")
        problems += 1
    for page, target in find_broken_links(pages):
        print(f"BROKEN-LINK   {page} -> {target}")
        problems += 1
    for name, text in pages.items():
        meta, _ = parse(text)
        if not meta:
            print(f"NO-FRONTMATTER {name}")
            problems += 1
            continue
        if not has_min_links(text, schema.min_wikilinks):
            print(f"UNDER-LINKED  {name}: <{schema.min_wikilinks} wikilinks")
            problems += 1
        unknown = schema.validate_tags(meta.get("tags", []))
        if unknown:
            print(f"UNKNOWN-TAGS  {name}: {unknown}")
            problems += 1
        if schema.predicates:
            bad_preds = sorted(
                {p for p in extract_relation_predicates(text) if p not in schema.predicates}
            )
            if bad_preds:
                print(f"UNKNOWN-PRED  {name}: {bad_preds}")
                problems += 1
        if text.count("\n") > schema.max_page_lines:
            print(f"OVERSIZED     {name}: > {schema.max_page_lines} lines")
            problems += 1

    print(f"\nlint: {len(pages)} pages, {problems} problems")
    return problems


if __name__ == "__main__":
    raise SystemExit(1 if run() else 0)
