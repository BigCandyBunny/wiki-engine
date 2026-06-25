"""--limit must cap the number of NEW/CHANGED sources processed, so repeated
runs walk the corpus in batches. The old behaviour sliced sources[:limit]
BEFORE the unchanged-skip, so batch 2 re-targeted the same first N and did
nothing new. This guards the batch-walk semantics."""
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


class Client:
    def __init__(self):
        self.extracted = []

    def embed(self, text):
        return [0.1, 0.2]

    def generate_json(self, prompt, system=None):
        if system == prompts.EXTRACT_SYSTEM:
            # name each entity after the source token so we can see which ran
            for tok in ("S0", "S1", "S2", "S3", "S4"):
                if f"TOKEN_{tok} " in prompt:
                    self.extracted.append(tok)
                    return {"items": [{"name": f"E{tok}", "type": "entity",
                                       "salience": 0.9, "summary": tok,
                                       "tags": ["t"]}]}
            return {"items": []}
        return {"relations": []}


def _vault(tmp_path, n=5):
    v = tmp_path / "vault"
    (v / "raw" / "articles").mkdir(parents=True)
    (v / "entities").mkdir()
    (v / "SCHEMA.md").write_text(SCHEMA)
    for i in range(n):
        (v / "raw" / "articles" / f"s{i}.md").write_text(f"TOKEN_S{i} body")
    return v


def _run(cfg, client, limit):
    run(limit=limit, dry_run=False, cfg=cfg, client=client,
        store=VectorStore(cfg.index_db))


def test_limit_walks_corpus_in_batches(tmp_path):
    v = _vault(tmp_path, n=5)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    client = Client()

    _run(cfg, client, limit=2)            # batch 1: first 2 new sources
    assert len(client.extracted) == 2

    _run(cfg, client, limit=2)            # batch 2: next 2 (NOT the same two)
    assert len(client.extracted) == 4
    assert len(set(client.extracted)) == 4   # all distinct -> real progress

    _run(cfg, client, limit=2)            # batch 3: only 1 left
    assert len(client.extracted) == 5
    assert sorted(set(client.extracted)) == ["S0", "S1", "S2", "S3", "S4"]

    _run(cfg, client, limit=2)            # nothing left
    assert len(client.extracted) == 5
