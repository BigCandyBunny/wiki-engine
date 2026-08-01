"""Schema: controlled tag taxonomy + page-creation thresholds.

The human-authored SCHEMA.md carries a fenced ```yaml block that the engine
reads. Keeps conventions human-readable and machine-enforceable in one file.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import yaml

_YAML_BLOCK = re.compile(r"```ya?ml\n(.*?)\n```", re.DOTALL)


FALLBACK_PREDICATE = "related-to"


@dataclass
class Schema:
    tags: set[str] = field(default_factory=set)
    predicates: set[str] = field(default_factory=set)
    min_sources_for_page: int = 2
    max_page_lines: int = 200
    min_wikilinks: int = 2

    @classmethod
    def from_yaml(cls, text: str) -> "Schema":
        data = yaml.safe_load(text) or {}
        return cls(
            tags=set(data.get("tags", [])),
            predicates=set(data.get("predicates", [])),
            min_sources_for_page=data.get("min_sources_for_page", 2),
            max_page_lines=data.get("max_page_lines", 200),
            min_wikilinks=data.get("min_wikilinks", 2),
        )

    @classmethod
    def from_schema_md(cls, md_text: str) -> "Schema":
        m = _YAML_BLOCK.search(md_text)
        if not m:
            raise ValueError("SCHEMA.md has no ```yaml block")
        return cls.from_yaml(m.group(1))

    def validate_tags(self, tags: list[str]) -> list[str]:
        """Return tags not in the controlled taxonomy."""
        return [t for t in tags if t not in self.tags]

    def should_create_page(self, source_count: int, central: bool,
                           min_sources_override: int | None = None) -> bool:
        """A page is warranted at >=min_sources, or if central to one source.

        `min_sources_override` (the --min-sources flag) makes the threshold
        binding and IGNORES centrality. Measured on the real vault 2026-08-01:
        `central` is set on 3529 of 3958 entities (89%), so the default
        `central or ...` rule gives a page to nearly everything — including the
        87.7% of entities appearing in exactly one source, which by definition
        bridge nothing. Deferring to centrality here would make the flag a no-op,
        so the override deliberately wins.
        """
        if min_sources_override is not None:
            return source_count >= min_sources_override
        return central or source_count >= self.min_sources_for_page

    def coerce_predicate(self, predicate: str) -> str:
        """Normalise to a known predicate; unknown ones fall back to related-to."""
        p = (predicate or "").strip().lower()
        return p if p in self.predicates else FALLBACK_PREDICATE
