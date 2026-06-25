"""Pass-2 link assembly: duplicate targets collapse to one wikilink, and kept
links follow neighbour similarity order, not the model's arbitrary emit order."""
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

# A is nearest to B, then C, then D (by the embeddings below).
VEC = {"Aaa": [1.0, 0.0], "Bbb": [0.99, 0.02], "Ccc": [0.8, 0.4], "Ddd": [0.3, 0.9]}
SRC = {"SA": "Aaa", "SB": "Bbb", "SC": "Ccc", "SD": "Ddd"}


class Client:
    def embed(self, text):
        for name, v in VEC.items():
            if text.startswith(f"{name}:"):
                return v
        return [0.0, 0.0]

    def generate_json(self, prompt, system=None):
        if system == prompts.EXTRACT_SYSTEM:
            for tok, name in SRC.items():
                if f"{tok} " in prompt:
                    return {"items": [{"name": name, "type": "entity",
                                       "salience": 0.9, "summary": name, "tags": ["t"]}]}
            return {"items": []}
        if not prompt.startswith('SOURCE entity: "Aaa"'):
            return {"relations": []}
        # For A: emit out-of-order + a duplicate B; D omitted.
        return {"relations": [
            {"target": "Ccc", "predicate": "related-to", "statement": "c"},
            {"target": "Bbb", "predicate": "related-to", "statement": "b1"},
            {"target": "Bbb", "predicate": "related-to", "statement": "b2"},
        ]}


def test_links_dedup_and_follow_similarity_order(tmp_path):
    v = tmp_path / "vault"
    (v / "raw" / "articles").mkdir(parents=True)
    (v / "entities").mkdir()
    (v / "SCHEMA.md").write_text(SCHEMA)
    for tok in SRC:
        (v / "raw" / "articles" / f"{tok}.md").write_text(f"{tok} body")
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))

    run(limit=None, dry_run=False, cfg=cfg, client=Client(), store=VectorStore(cfg.index_db))

    aaa = (v / "entities" / "aaa.md").read_text()
    # B appears exactly once (duplicate collapsed)
    assert aaa.count("[[bbb|Bbb]]") == 1
    # and B is listed before C (B is the nearer neighbour), despite the model
    # emitting C first
    assert aaa.index("[[bbb|Bbb]]") < aaa.index("[[ccc|Ccc]]")
