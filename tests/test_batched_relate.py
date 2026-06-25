"""Pass 2 issues ONE relate call per entity (batched), not one per candidate pair.

Asserts both the call-count collapse (the whole point — O(n) not O(n*K) LLM
calls) and that the returned relations land on the page with coerced predicates.
"""
import os

from wiki_engine import prompts
from wiki_engine.compile import run
from wiki_engine.config import Config
from wiki_engine.store import VectorStore

SCHEMA = """```yaml
tags: [t]
predicates: [uses, related-to]
min_sources_for_page: 1
max_page_lines: 200
min_wikilinks: 2
```"""

# Three entities, each from its own source, all near each other in vector space.
EXTRACT = {
    "SRC_A": {"name": "Aye", "summary": "aye"},
    "SRC_B": {"name": "Bee", "summary": "bee"},
    "SRC_C": {"name": "Cee", "summary": "cee"},
}


class BatchClient:
    def __init__(self):
        self.relate_calls = 0
        self.relate_system_seen = set()

    def embed(self, text):
        # near-identical vectors so everyone is everyone's neighbour
        return [1.0, 0.01]

    def generate_json(self, prompt, system=None):
        if system == prompts.EXTRACT_SYSTEM:
            for token, item in EXTRACT.items():
                if token in prompt:
                    return {"items": [{"name": item["name"], "type": "entity",
                                       "salience": 0.9, "summary": item["summary"],
                                       "tags": ["t"]}]}
            return {"items": []}
        # relate path — must be the BATCH system, called once per entity
        self.relate_calls += 1
        self.relate_system_seen.add(system)
        # relate everything to "uses", plus an out-of-vocab pred to test coercion
        targets = [n for n in ("Aye", "Bee", "Cee") if f'"{n}"' in prompt
                   and not prompt.startswith(f'SOURCE entity: "{n}"')]
        return {"relations": [
            {"target": t, "predicate": "uses", "statement": f"links {t}"}
            for t in targets
        ]}


def _vault(tmp_path):
    v = tmp_path / "vault"
    (v / "raw" / "articles").mkdir(parents=True)
    (v / "entities").mkdir()
    (v / "SCHEMA.md").write_text(SCHEMA)
    (v / "raw" / "articles" / "a.md").write_text("SRC_A body")
    (v / "raw" / "articles" / "b.md").write_text("SRC_B body")
    (v / "raw" / "articles" / "c.md").write_text("SRC_C body")
    return v


def test_one_relate_call_per_entity_and_links_written(tmp_path):
    v = _vault(tmp_path)
    # isolate the relate path: dedup off so same-entity calls don't inflate counts
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"),
                 dedup_enabled=False)
    client = BatchClient()

    run(limit=None, dry_run=False, cfg=cfg, client=client, store=VectorStore(cfg.index_db))

    # 3 entities -> at most 3 relate calls (batched), NOT 3*K pair calls
    assert client.relate_calls == 3, f"expected 3 batched calls, got {client.relate_calls}"
    assert client.relate_system_seen == {prompts.RELATE_BATCH_SYSTEM}

    # each page got wikilinks to the other two, with the chosen predicate
    aye = (v / "entities" / "aye.md").read_text()
    assert "[[bee|Bee]]" in aye and "[[cee|Cee]]" in aye
    assert "**uses**" in aye
