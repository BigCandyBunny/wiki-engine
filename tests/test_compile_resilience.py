"""A malformed model response on one source must not abort the whole batch."""
import os

from wiki_engine import prompts
from wiki_engine.compile import run
from wiki_engine.config import Config
from wiki_engine.store import VectorStore

SCHEMA = """```yaml
tags: [llms]
min_sources_for_page: 1
max_page_lines: 200
min_wikilinks: 2
```"""

ENTITY_BY_TOKEN = {"TOKEN_ALPHA": "Alpha", "TOKEN_BETA": "Beta"}


class FakeClient:
    def embed(self, text):
        return [0.1, 0.2, 0.3]

    def generate_json(self, prompt, system=None):
        if system == prompts.EXTRACT_SYSTEM:
            if "TOKEN_BAD" in prompt:
                raise ValueError("malformed json from model")
            if "TOKEN_STRSAL" in prompt:
                # model returned salience as a STRING — must not crash the run
                return {"items": [{"name": "Gamma", "type": "entity",
                                   "salience": "0.9", "summary": "gamma",
                                   "tags": ["llms"]}]}
            for token, name in ENTITY_BY_TOKEN.items():
                if token in prompt:
                    return {"items": [{"name": name, "type": "entity",
                                       "salience": 0.9, "summary": name.lower(),
                                       "tags": ["llms"]}]}
            return {"items": []}
        return {"related": True, "predicate": "relates-to", "statement": "x"}


def _vault(tmp_path):
    v = tmp_path / "vault"
    (v / "raw" / "articles").mkdir(parents=True)
    (v / "entities").mkdir()
    (v / "SCHEMA.md").write_text(SCHEMA)
    (v / "raw" / "articles" / "a.md").write_text("TOKEN_ALPHA body")
    (v / "raw" / "articles" / "bad.md").write_text("TOKEN_BAD body")
    (v / "raw" / "articles" / "b.md").write_text("TOKEN_BETA body")
    (v / "raw" / "articles" / "s.md").write_text("TOKEN_STRSAL body")
    return v


def test_bad_source_is_skipped_others_still_written(tmp_path):
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    store = VectorStore(cfg.index_db)

    run(limit=None, dry_run=False, cfg=cfg, client=FakeClient(), store=store)

    written = sorted(os.listdir(v / "entities"))
    assert "alpha.md" in written
    assert "beta.md" in written            # batch continued past the bad source
    assert "bad.md" not in written         # the failing source produced no page
    assert "gamma.md" in written           # string salience coerced, not crashed
