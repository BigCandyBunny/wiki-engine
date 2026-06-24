from wiki_engine.schema import Schema

SCHEMA_MD = """# SCHEMA

Human-readable conventions here.

```yaml
tags:
  - ai-ml
  - agentic-ai
  - llms
  - security
min_sources_for_page: 2
max_page_lines: 200
min_wikilinks: 2
```

More prose.
"""


def test_loads_taxonomy_and_thresholds_from_schema_md():
    s = Schema.from_schema_md(SCHEMA_MD)
    assert "agentic-ai" in s.tags
    assert s.min_sources_for_page == 2
    assert s.max_page_lines == 200
    assert s.min_wikilinks == 2


def test_validate_tags_returns_unknown_tags():
    s = Schema.from_schema_md(SCHEMA_MD)
    assert s.validate_tags(["ai-ml", "made-up"]) == ["made-up"]
    assert s.validate_tags(["llms", "security"]) == []


def test_should_create_page_respects_source_threshold_and_centrality():
    s = Schema.from_schema_md(SCHEMA_MD)
    assert s.should_create_page(source_count=2, central=False) is True
    assert s.should_create_page(source_count=1, central=False) is False
    assert s.should_create_page(source_count=1, central=True) is True   # central overrides
