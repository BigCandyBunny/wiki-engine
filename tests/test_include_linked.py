"""--include-linked: keep sub-threshold bridges, and give them pages.

--min-sources 2 does two things, and the second is easy to miss: a sub-threshold
entity is excluded as a PAGE, and also as a LINK CANDIDATE. So every filtered
page silently loses its single-source relations.

That matters because those are often the interesting ones. On the real vault
2026-08-02, a-barrel-of-intelligence linked to claude-xai-ammonia-research,
norway-s-ai-research-centers-investment and agentic-ai-for-energy-system-
optimization — all single-source, all exactly the cross-domain bridges the wiki
exists to surface.

--include-linked therefore (a) allows sub-threshold entities as link candidates,
and (b) with --rewrite-missing, gives a page to anything an existing page links
to. One hop: those pages do not in turn pull in their own targets, or the
closure swallows the whole store and the filter is pointless.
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
        return {"related": True, "predicate": "related-to",
                "statement": "s", "target": "Bent",
                "relations": [{"target": "Bent", "predicate": "related-to",
                               "statement": "s"}]}


def _vault(tmp_path):
    """Aent has TWO sources (qualifies at min_sources=2); Bent has one."""
    v = tmp_path / "vault"
    (v / "raw" / "articles").mkdir(parents=True)
    (v / "entities").mkdir()
    (v / "SCHEMA.md").write_text(SCHEMA)
    (v / "raw" / "articles" / "a1.md").write_text("TOKEN_A body one")
    (v / "raw" / "articles" / "a2.md").write_text("TOKEN_A body two")
    (v / "raw" / "articles" / "b.md").write_text("TOKEN_B body")
    return v


def _run(cfg, client, **kw):
    run(limit=None, dry_run=False, cfg=cfg, client=client,
        store=VectorStore(cfg.index_db), **kw)


def test_sub_threshold_entity_is_dropped_as_a_link_candidate_by_default(tmp_path):
    """The cost of --min-sources that is easy to miss. Documents current behaviour."""
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    _run(cfg, CountingClient(), min_sources=2)

    assert "aent.md" in set(os.listdir(v / "entities"))
    assert "[[bent" not in (v / "entities" / "aent.md").read_text()


def test_include_linked_keeps_the_sub_threshold_bridge(tmp_path):
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    _run(cfg, CountingClient(), min_sources=2, include_linked=True)

    # The bridge survives as a relation on the qualifying page...
    assert "[[bent" in (v / "entities" / "aent.md").read_text()
    # ...but Bent still has no page of its own yet.
    assert "bent.md" not in set(os.listdir(v / "entities"))


def test_rewrite_missing_with_include_linked_gives_the_target_a_page(tmp_path):
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    client = CountingClient()

    _run(cfg, client, min_sources=2, include_linked=True)
    assert "bent.md" not in set(os.listdir(v / "entities"))

    _run(cfg, client, rewrite_missing=True, include_linked=True, min_sources=2)

    # The dangling bridge is now a real graph edge.
    assert "bent.md" in set(os.listdir(v / "entities"))


def test_without_include_linked_the_target_stays_page_less(tmp_path):
    """Guard against the flag being a no-op: default behaviour must not change."""
    v = _vault(tmp_path)
    cfg = Config(vault=str(v), index_db=str(tmp_path / "idx" / "v.db"))
    client = CountingClient()

    _run(cfg, client, min_sources=2)
    _run(cfg, client, rewrite_missing=True, min_sources=2)

    assert "bent.md" not in set(os.listdir(v / "entities"))
