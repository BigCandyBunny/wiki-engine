"""The store resolves an entity's canonical key so a later surface-form variant
maps back to the first-seen record (dedup that survives across runs)."""
from wiki_engine.store import VectorStore


def test_record_for_canonical_maps_variant_to_first_seen(tmp_path):
    s = VectorStore(str(tmp_path / "v.db"))
    s.upsert_record("Vector Database", [0.1, 0.2], "a store", ["t"], ["x.md"], False)

    # a casing variant shares the canonical key -> resolves to the first name
    assert s.record_for_canonical("vector database") == "Vector Database"
    # a distinct parenthetical-disambiguated entity does NOT resolve to it
    s.upsert_record("Mercury (planet)", [0.3, 0.4], "planet", ["t"], ["y.md"], False)
    assert s.record_for_canonical("mercury (element)") is None
    assert s.record_for_canonical("mercury (planet)") == "Mercury (planet)"
    # an unknown canonical key resolves to nothing
    assert s.record_for_canonical("graph neural network") is None
    s.close()
