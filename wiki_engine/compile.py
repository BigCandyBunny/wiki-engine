"""Compile pass: raw sources -> embedded, cross-referenced wiki entities.

Pipeline per the Karpathy "compile once, query forever" model:
  extract (qwen3) -> embed (nomic) -> index (sqlite) -> relate (qwen3) -> write.

Run:  python -m wiki_engine.compile [--limit N] [--dry-run]
"""
from __future__ import annotations

import argparse
import glob
import os

from . import config, prompts
from .frontmatter import render
from .links import has_min_links
from .naming import slug, wikilink
from .ollama_client import OllamaClient
from .provenance import footnote
from .schema import Schema
from .store import VectorStore, top_k_cosine


def _load_schema(cfg: config.Config) -> Schema:
    path = os.path.join(cfg.vault, "SCHEMA.md")
    with open(path, encoding="utf-8") as f:
        return Schema.from_schema_md(f.read())


def _entity_path(cfg: config.Config, name: str) -> str:
    return os.path.join(cfg.vault, "entities", f"{slug(name)}.md")


def _write_entity(cfg, name, summary, tags, sources, links, dry_run):
    """Create/refresh an entity page with frontmatter + provenance + wikilinks."""
    path = _entity_path(cfg, name)
    body_links = "\n".join(
        f"- {wikilink(t)} — **{pred}** — {stmt}" for t, pred, stmt in links
    )
    prov = " ".join(footnote(s) for s in sources) if len(sources) >= 3 else ""
    body = f"{summary} {prov}\n\n## Related\n{body_links}\n"
    meta = {
        "title": name,
        "type": "entity",
        "tags": tags,
        "sources": sources,
        "updated": "auto",
    }
    text = render(meta, body)
    if not has_min_links(text) and links:
        pass  # links present; enforcement is advisory at write time
    if dry_run:
        print(f"[dry-run] would write {path} ({len(links)} links)")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def run(limit: int | None, dry_run: bool, cfg=None, client=None, store=None) -> None:
    cfg = cfg or config.load()
    schema = _load_schema(cfg)
    client = client or OllamaClient(cfg.ollama_url, cfg.gen_model, cfg.embed_model)
    store = store or VectorStore(cfg.index_db)

    raw_glob = os.path.join(cfg.vault, "raw", "**", "*.md")
    sources = sorted(glob.glob(raw_glob, recursive=True))
    if limit:
        sources = sources[:limit]
    print(f"compiling {len(sources)} raw sources from {cfg.vault}/raw")

    # Pass 1: extract + embed + index. A bad model response skips one source.
    extracted: dict[str, dict] = {}
    skipped = 0
    for src in sources:
        with open(src, encoding="utf-8") as f:
            text = f.read()
        rel = os.path.relpath(src, cfg.vault)
        try:
            result = client.generate_json(
                prompts.extract_prompt(text, list(schema.tags)), prompts.EXTRACT_SYSTEM
            )
        except Exception as e:  # malformed JSON, timeout, etc. — skip, keep going
            skipped += 1
            print(f"  SKIP extract {rel}: {type(e).__name__}")
            continue
        for item in result.get("items", []):
            name = item["name"].strip()
            if not schema.should_create_page(1, item.get("salience", 0) >= 0.6):
                continue
            rec = extracted.setdefault(
                name, {"summary": item.get("summary", ""), "tags": [], "sources": []}
            )
            rec["tags"] = sorted(set(rec["tags"]) | set(item.get("tags", [])))
            rec["sources"].append(rel)
            store.upsert(name, client.embed(f"{name}: {item.get('summary','')}"))
        print(f"  extracted {len(result.get('items', []))} from {rel}")

    # Pass 2: relate via nearest-neighbour candidates, then write.
    # Load the vector matrix ONCE and reuse stored vectors — no per-entity
    # re-embedding, no per-entity table reload (avoids O(n^2) DB I/O).
    names, matrix = store.all_vectors()
    row = {n: i for i, n in enumerate(names)}
    for name, rec in extracted.items():
        i = row.get(name)
        if i is None:
            continue
        # nearest from the preloaded matrix; +1 then drop self
        neighbours = top_k_cosine(matrix[i], matrix, cfg.top_k + 1)
        candidates = [names[j] for j, _ in neighbours if names[j] != name][: cfg.top_k]
        links = []
        for cand in candidates:
            if cand not in extracted:
                continue
            try:
                verdict = client.generate_json(
                    prompts.relate_prompt(
                        name, rec["summary"], cand, extracted[cand]["summary"],
                        sorted(schema.predicates),
                    ),
                    prompts.RELATE_SYSTEM,
                )
            except Exception as e:  # bad response — skip this candidate pair
                print(f"    skip relate {name}->{cand}: {type(e).__name__}")
                continue
            if verdict.get("related"):
                pred = schema.coerce_predicate(verdict.get("predicate", ""))
                links.append((cand, pred, verdict.get("statement", "")))
        _write_entity(cfg, name, rec["summary"], rec["tags"], rec["sources"], links, dry_run)
        print(f"  wrote entity '{name}' with {len(links)} relations")

    store.close()
    print(f"compile complete: {len(extracted)} entities, {skipped} sources skipped")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile raw sources into the wiki.")
    ap.add_argument("--limit", type=int, default=None, help="cap number of sources")
    ap.add_argument("--dry-run", action="store_true", help="do not write pages")
    args = ap.parse_args()
    run(args.limit, args.dry_run)


if __name__ == "__main__":
    main()
