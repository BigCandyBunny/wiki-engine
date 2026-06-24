from wiki_engine.naming import slug, wikilink


def test_slug_is_kebab_lowercase():
    assert slug("Agentic RAG") == "agentic-rag"
    assert slug("Retrieval-Augmented Generation") == "retrieval-augmented-generation"
    assert slug("AI/ML Ops") == "ai-ml-ops"


def test_slug_collapses_and_trims_separators():
    assert slug("  Multi   Agent  Systems ") == "multi-agent-systems"
    assert slug("C++ & Rust!") == "c-rust"


def test_wikilink_targets_slug_with_title_alias():
    assert wikilink("AI agent") == "[[ai-agent|AI agent]]"
