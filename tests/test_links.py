from wiki_engine.links import (
    extract_wikilinks,
    link_count,
    has_min_links,
    find_orphans,
    find_broken_links,
    extract_relation_predicates,
)


def test_extract_plain_and_aliased_wikilinks():
    text = "See [[Agentic AI]] and [[RAG|retrieval]] for more."
    assert extract_wikilinks(text) == ["Agentic AI", "RAG"]


def test_extract_ignores_non_links_and_dedupes_in_count():
    text = "[[A]] then [[A]] again and [[B]]."
    assert link_count(text) == 3            # raw occurrences
    assert set(extract_wikilinks(text)) == {"A", "B"}


def test_has_min_links_enforces_two_distinct_targets():
    assert has_min_links("[[A]] [[B]]") is True
    assert has_min_links("[[A]] [[A]]") is False     # same target, not 2 distinct
    assert has_min_links("[[A]]") is False
    assert has_min_links("no links") is False


def test_find_orphans_returns_pages_with_no_inbound_links():
    pages = {
        "A": "links to [[B]]",
        "B": "links to [[A]]",
        "C": "lonely page, links to [[A]]",   # C has outbound but no inbound
    }
    assert find_orphans(pages) == ["C"]


def test_find_broken_links_flags_targets_with_no_page():
    pages = {
        "A": "see [[B]] and [[Ghost]]",
        "B": "back to [[A]]",
    }
    assert find_broken_links(pages) == [("A", "Ghost")]


def test_extract_relation_predicates_from_related_bullets():
    text = (
        "## Related\n"
        "- [[a|A]] — **depends-on** — needs A at runtime\n"
        "- [[b|B]] — **is-a** — a kind of B\n"
        "- [[c|C]] — plain line without predicate\n"
    )
    assert extract_relation_predicates(text) == ["depends-on", "is-a"]
