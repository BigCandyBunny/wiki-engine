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
