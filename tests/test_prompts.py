"""The batched relate prompt must present every candidate and constrain the
predicate vocabulary, so one LLM call can label a whole neighbourhood at once."""
from wiki_engine import prompts


def test_relate_batch_prompt_lists_all_candidates_and_vocab():
    candidates = [("Beta", "the beta thing"), ("Gamma", "the gamma thing")]
    p = prompts.relate_batch_prompt(
        "Alpha", "the alpha thing", candidates, predicates=["uses", "part-of"]
    )
    # every candidate name + summary is offered to the model
    assert "Alpha" in p and "the alpha thing" in p
    assert "Beta" in p and "Gamma" in p
    # vocabulary is constrained
    assert "uses" in p and "part-of" in p
    # the model is told to key each verdict by target so we can map it back
    assert "target" in p.lower()


def test_relate_batch_prompt_empty_candidates_is_still_valid_text():
    p = prompts.relate_batch_prompt("Solo", "alone", [], predicates=["related-to"])
    assert "Solo" in p


def test_same_entity_prompt_names_both_and_asks_same():
    p = prompts.same_entity_prompt("RAG", "an acronym", "Retrieval-Augmented Generation", "the method")
    assert "RAG" in p and "Retrieval-Augmented Generation" in p
    assert "same" in p.lower()
