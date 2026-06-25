"""Prompt templates for the Qwen compile passes.

Kept as plain functions returning strings so they can be reviewed and tested
without invoking the model.
"""
from __future__ import annotations

EXTRACT_SYSTEM = (
    "You are a knowledge-base compiler. Extract only entities/concepts that are "
    "substantive (named systems, methods, organizations, or ideas), not passing "
    "mentions. Reply as JSON."
)


def extract_prompt(source_text: str, taxonomy: list[str]) -> str:
    return (
        "From the SOURCE below, list the substantive entities and concepts.\n"
        "For each, give: name, type (entity|concept), salience (0-1), and one-line summary.\n"
        f"Choose tags only from this taxonomy: {', '.join(sorted(taxonomy))}.\n"
        'Return JSON: {"items": [{"name":..., "type":..., "salience":..., '
        '"summary":..., "tags":[...]}]}.\n\n'
        f"SOURCE:\n{source_text[:6000]}"
    )


RELATE_SYSTEM = (
    "You label relationships between knowledge-base entities. Be precise and "
    "concise. If two entities are not meaningfully related, say so. Reply as JSON."
)


def relate_prompt(
    entity: str,
    entity_summary: str,
    candidate: str,
    candidate_summary: str,
    predicates: list[str] | None = None,
) -> str:
    vocab = ", ".join(sorted(predicates)) if predicates else (
        "is-a, part-of, depends-on, uses, implements, enables, competes-with, "
        "alternative-to, complements, contradicts, precedes, related-to"
    )
    return (
        f'Entity A: "{entity}" — {entity_summary}\n'
        f'Entity B: "{candidate}" — {candidate_summary}\n\n'
        "Are A and B meaningfully related? If yes, choose the single best "
        f"directional predicate ONLY from this list: {vocab}.\n"
        'Return JSON: {"related": true|false, "predicate": "<one from the list>", '
        '"statement": "one sentence describing the relationship"}.'
    )


SAME_ENTITY_SYSTEM = (
    "You decide whether two short entity descriptions denote the SAME real-world "
    "entity (e.g. an acronym and its expansion, or two names for one thing). Be "
    "strict: entities that are merely related, of the same kind, or commonly used "
    "together are NOT the same. When unsure, answer false. Reply as JSON."
)


def same_entity_prompt(a: str, a_summary: str, b: str, b_summary: str) -> str:
    """Gate for embedding-based dedup: confirm a near-duplicate pair really is one
    entity before merging their pages (a false merge silently corrupts a page)."""
    return (
        f'Entity 1: "{a}" — {a_summary}\n'
        f'Entity 2: "{b}" — {b_summary}\n\n'
        "Do these two descriptions refer to the SAME entity (the same specific "
        "thing — e.g. an acronym vs its full name)? Different-but-related entities "
        "(a tool vs its category, a part vs its whole) are NOT the same.\n"
        'Return JSON: {"same": true|false}.'
    )


RELATE_BATCH_SYSTEM = (
    "You label relationships from one source entity to several candidate "
    "entities at once. Judge each candidate independently. Be precise: include "
    "ONLY candidates that are meaningfully related; omit the rest. Reply as JSON."
)


def relate_batch_prompt(
    entity: str,
    entity_summary: str,
    candidates: list[tuple[str, str]],
    predicates: list[str] | None = None,
) -> str:
    """One prompt covering ALL candidate neighbours of `entity`.

    Collapses the old per-pair relate calls (O(n·K) LLM calls) into one call
    per entity (O(n)). The model returns a `relations` array keyed by `target`
    so each verdict maps back to its candidate.
    """
    vocab = ", ".join(sorted(predicates)) if predicates else (
        "is-a, part-of, depends-on, uses, implements, enables, competes-with, "
        "alternative-to, complements, contradicts, precedes, related-to"
    )
    cand_lines = "\n".join(
        f'- "{name}" — {summary}' for name, summary in candidates
    )
    return (
        f'SOURCE entity: "{entity}" — {entity_summary}\n\n'
        f"CANDIDATE entities:\n{cand_lines}\n\n"
        "For each candidate that is meaningfully related to the SOURCE, choose "
        f"the single best directional predicate ONLY from this list: {vocab}.\n"
        "Omit candidates that are not related. Each relation's \"target\" must be "
        "copied verbatim from a candidate name above.\n"
        'Return JSON: {"relations": [{"target": "<candidate name>", '
        '"predicate": "<one from the list>", '
        '"statement": "one sentence describing the relationship"}]}.'
    )
