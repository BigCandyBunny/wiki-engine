"""--rewrite-missing: write pages that are absent, without re-extracting.

Motivated by a real gap on 2026-08-02. The backfill was killed and restarted;
on restart its already-extracted sources counted as "unchanged", so their
entities were never *touched* — and pass 2 only iterates touched entities. The
result was 644 legitimate multi-source entities with no page on disk, and 1276
broken links pointing at them.

Re-extracting to fix that costs ~15 h for a 13% gap. This mode skips extraction
entirely and writes only the absent pages, which is ~1 h.
"""
import os

from wiki_engine import prompts
from wiki_engine.compile import run
from wiki_engine.config import Config
from wiki_engine.store import VectorStore

SCHEMA = """```yaml
tags: [t]
predicates: [related-to]
min_sources_for_page: 1
max_page_lines: 200
min_wikilinks: 2
```"""

NAME_BY_TOKEN = {"TOKEN_A": "Aent", "TOKEN_B": "Bent"}


class CountingClient:
    """Records extraction calls so a test can assert none happened."""

    def __init__(self):
        self.extracted_tokens = []

    def embed(self, text):
        return [0.1, 0.2]

    def generate_json(self, prompt, system=None):
        if system == prompts.EXTRACT_SYSTEM:
            for token, name in NAME_BY_TOKEN.items():
                if token in prompt:
                    self.extracted_tokens.append(token)
                    return {"items": [{"name": name, "type": "entity",
                                       "salience": 0.9, "summary": name,
                                       "tags": ["t"]}]}
            return {"items": []}
        return {"related": True, "predicate": "related-to", "statement": "s"}


def _vault(tmp_path):
    v = tmp_path / "vault"
    (v / "raw" / "articles").mkdir(parents=True)
    (v / "entities").mkdir()
    (v / "SCHEMA.md").write_text(SCHEMA)
    (v / "raw" / "articles" / "a.md").write_text("TOKEN_A body")
    (v / "raw" / "articles" / "b.md").write_text("TOKEN_B body")
    return v


def _run(cfg, client, **kw):
    run(limit=None, dry_run=False, cfg=cfg, client=client,
        store=VectorStore(cfg.index_db), **kw)


def test_rewrite_missing_restores_a_deleted_page_without_re_extracting(tmp_path):
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    client = CountingClient()

    _run(cfg, client)
    assert set(os.listdir(v / "entities")) == {"aent.md", "bent.md"}
    extracted_before = sorted(client.extracted_tokens)

    os.remove(v / "entities" / "aent.md")          # the 644-gap situation
    _run(cfg, client, rewrite_missing=True)

    # The page comes back...
    assert set(os.listdir(v / "entities")) == {"aent.md", "bent.md"}
    # ...and cost nothing in extraction: the sources are unchanged, and this
    # mode must not re-read them. That is the whole point over --full.
    assert sorted(client.extracted_tokens) == extracted_before


def test_rewrite_missing_leaves_existing_pages_alone(tmp_path):
    """Only absent pages are written — this is a repair, not a rebuild."""
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    client = CountingClient()

    _run(cfg, client)
    os.remove(v / "entities" / "aent.md")
    marker = "SENTINEL — must not be overwritten"
    (v / "entities" / "bent.md").write_text(marker)

    _run(cfg, client, rewrite_missing=True)

    assert os.path.exists(v / "entities" / "aent.md")
    assert (v / "entities" / "bent.md").read_text() == marker


def test_rewrite_missing_still_honours_the_min_sources_threshold(tmp_path):
    """The repair must not smuggle in pages the filter deliberately excluded."""
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    client = CountingClient()

    _run(cfg, client)                                   # SCHEMA min is 1: both written
    os.remove(v / "entities" / "aent.md")
    os.remove(v / "entities" / "bent.md")

    # Both entities have exactly one source, so at --min-sources 2 neither
    # warrants a page and the repair must write nothing.
    _run(cfg, client, rewrite_missing=True, min_sources=2)
    assert os.listdir(v / "entities") == []
