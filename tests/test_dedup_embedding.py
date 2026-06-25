"""Embedding-based dedup: a near-duplicate entity merges ONLY when the LLM
confirms it is the same entity. The cosine threshold gates when to ask; the LLM
is the gate, so a high-similarity-but-distinct pair must NOT merge."""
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

# src1 -> "Retrieval-Augmented Generation", src2 -> "RAG". Same embedding (near
# duplicate) but NO casing/whitespace overlap, so only embedding dedup can merge.
SRC = {"SRC1": "Retrieval-Augmented Generation", "SRC2": "RAG"}


class Client:
    def __init__(self, llm_says_same):
        self.llm_says_same = llm_says_same
        self.same_entity_calls = 0

    def embed(self, text):
        # both RAG forms embed identically; anything else is orthogonal
        if text.startswith("Retrieval-Augmented Generation:") or text.startswith("RAG:"):
            return [1.0, 0.0]
        return [0.0, 1.0]

    def generate_json(self, prompt, system=None):
        if system == prompts.EXTRACT_SYSTEM:
            for tok, name in SRC.items():
                if f"{tok} " in prompt:
                    return {"items": [{"name": name, "type": "entity",
                                       "salience": 0.9, "summary": name, "tags": ["t"]}]}
            return {"items": []}
        if system == prompts.SAME_ENTITY_SYSTEM:
            self.same_entity_calls += 1
            return {"same": self.llm_says_same}
        return {"relations": []}


def _vault(tmp_path):
    v = tmp_path / "vault"
    (v / "raw" / "articles").mkdir(parents=True)
    (v / "entities").mkdir()
    (v / "SCHEMA.md").write_text(SCHEMA)
    (v / "raw" / "articles" / "a.md").write_text("SRC1 body")
    (v / "raw" / "articles" / "b.md").write_text("SRC2 body")
    return v


def test_near_duplicate_merges_when_llm_confirms(tmp_path):
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"),
                 dedup_enabled=True)
    client = Client(llm_says_same=True)

    run(limit=None, dry_run=False, cfg=cfg, client=client, store=VectorStore(cfg.index_db))

    assert client.same_entity_calls == 1                      # the gate was consulted
    pages = sorted(os.listdir(v / "entities"))
    assert pages == ["retrieval-augmented-generation.md"]     # merged into first-seen
    page = (v / "entities" / "retrieval-augmented-generation.md").read_text()
    assert "raw/articles/a.md" in page and "raw/articles/b.md" in page


def test_near_duplicate_stays_separate_when_llm_denies(tmp_path):
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"),
                 dedup_enabled=True)
    client = Client(llm_says_same=False)

    run(limit=None, dry_run=False, cfg=cfg, client=client, store=VectorStore(cfg.index_db))

    assert client.same_entity_calls == 1
    pages = sorted(os.listdir(v / "entities"))
    assert pages == ["rag.md", "retrieval-augmented-generation.md"]   # NOT merged


def test_dedup_can_be_disabled(tmp_path):
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"),
                 dedup_enabled=False)
    client = Client(llm_says_same=True)

    run(limit=None, dry_run=False, cfg=cfg, client=client, store=VectorStore(cfg.index_db))

    assert client.same_entity_calls == 0                      # never consulted
    assert len(os.listdir(v / "entities")) == 2
