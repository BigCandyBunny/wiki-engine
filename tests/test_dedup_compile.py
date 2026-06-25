"""End-to-end: surface-form variants of one entity across sources collapse to a
single page, instead of forking (the real-run finding from design-notes 6b)."""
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

# src1 coins the cased forms; src2 coins lowercase variants of the SAME entities
# plus a parenthetical-disambiguated DISTINCT entity that must stay separate.
EXTRACT = {
    "SRC1": [{"name": "Large Language Model", "summary": "llm one"},
             {"name": "Vector Database", "summary": "vdb one"}],
    "SRC2": [{"name": "large language model", "summary": "llm two"},
             {"name": "vector database", "summary": "vdb two"},
             {"name": "Mercury (element)", "summary": "the metal"}],
}


class Client:
    def embed(self, text):
        return [0.5, 0.5]

    def generate_json(self, prompt, system=None):
        if system == prompts.EXTRACT_SYSTEM:
            for tok, items in EXTRACT.items():
                if tok in prompt:
                    return {"items": [dict(t, type="entity", salience=0.9, tags=["t"])
                                      for t in items]}
            return {"items": []}
        return {"relations": []}


def test_variants_collapse_to_single_page(tmp_path):
    v = tmp_path / "vault"
    (v / "raw" / "articles").mkdir(parents=True)
    (v / "entities").mkdir()
    (v / "SCHEMA.md").write_text(SCHEMA)
    (v / "raw" / "articles" / "a.md").write_text("SRC1 body")
    (v / "raw" / "articles" / "b.md").write_text("SRC2 body")
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))

    run(limit=None, dry_run=False, cfg=cfg, client=Client(), store=VectorStore(cfg.index_db))

    pages = sorted(os.listdir(v / "entities"))
    # casing variants merged (LLM, vector database) but the distinct parenthetical
    # entity (Mercury (element)) stays separate -> three pages, not five.
    assert pages == ["large-language-model.md", "mercury-element.md",
                     "vector-database.md"], pages
    # merged record accumulated BOTH sources (provenance preserved)
    llm = (v / "entities" / "large-language-model.md").read_text()
    assert "raw/articles/a.md" in llm and "raw/articles/b.md" in llm
