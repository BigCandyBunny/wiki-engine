"""Incremental compile: unchanged sources are skipped on re-run; new ones aren't."""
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

NAME_BY_TOKEN = {"TOKEN_A": "Aent", "TOKEN_B": "Bent", "TOKEN_C": "Cent"}


class CountingClient:
    """Records which sources it was asked to EXTRACT, so the test can assert
    that unchanged sources are not re-extracted."""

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


def _run(cfg, client):
    run(limit=None, dry_run=False, cfg=cfg, client=client, store=VectorStore(cfg.index_db))


def test_incremental_skips_unchanged_then_processes_new(tmp_path):
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    client = CountingClient()

    _run(cfg, client)                       # first run: both sources are new
    assert sorted(client.extracted_tokens) == ["TOKEN_A", "TOKEN_B"]
    assert set(os.listdir(v / "entities")) == {"aent.md", "bent.md"}

    _run(cfg, client)                       # nothing changed -> no re-extraction
    assert sorted(client.extracted_tokens) == ["TOKEN_A", "TOKEN_B"]

    (v / "raw" / "articles" / "c.md").write_text("TOKEN_C body")
    _run(cfg, client)                       # only the new source is processed
    assert client.extracted_tokens.count("TOKEN_C") == 1
    assert sorted(client.extracted_tokens) == ["TOKEN_A", "TOKEN_B", "TOKEN_C"]
    assert "cent.md" in os.listdir(v / "entities")


def test_changed_source_is_reprocessed(tmp_path):
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    client = CountingClient()

    _run(cfg, client)
    assert client.extracted_tokens.count("TOKEN_A") == 1

    (v / "raw" / "articles" / "a.md").write_text("TOKEN_A body EDITED")   # content changed
    _run(cfg, client)
    assert client.extracted_tokens.count("TOKEN_A") == 2                  # re-extracted
