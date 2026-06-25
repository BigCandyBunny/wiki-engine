from wiki_engine.naming import canonical_key, slug, wikilink


def test_canonical_key_merges_casing_and_whitespace_only():
    # casing + whitespace variants of the SAME entity collapse
    assert canonical_key("Vector Database") == canonical_key("vector database")
    assert canonical_key("  Multi-Agent   Systems ") == "multi-agent systems"


def test_canonical_key_keeps_disambiguators_distinct():
    # parenthetical disambiguators must NOT merge (would silently corrupt a page)
    assert canonical_key("Model (training)") != canonical_key("Model (inference)")
    assert canonical_key("Python (programming language)") != canonical_key("Python (snake)")
    # symbol-bearing names stay distinct
    assert canonical_key("C++") != canonical_key("C#")
    assert canonical_key("large language model") != canonical_key("LLM agent")


def test_canonical_key_never_empties_a_nonblank_name():
    # all-punctuation / parenthetical-only names must not collapse to "" (which
    # would make them all merge into one sink entity)
    assert canonical_key("(RAG)") != ""
    assert canonical_key("!!!") != ""
    assert canonical_key("(RAG)") != canonical_key("(TBD)")


def test_slug_is_kebab_lowercase():
    assert slug("Agentic RAG") == "agentic-rag"
    assert slug("Retrieval-Augmented Generation") == "retrieval-augmented-generation"
    assert slug("AI/ML Ops") == "ai-ml-ops"


def test_slug_collapses_and_trims_separators():
    assert slug("  Multi   Agent  Systems ") == "multi-agent-systems"
    assert slug("C++ & Rust!") == "c-rust"


def test_wikilink_targets_slug_with_title_alias():
    assert wikilink("AI agent") == "[[ai-agent|AI agent]]"
