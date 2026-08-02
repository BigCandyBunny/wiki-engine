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
from .cloud_client import CloudClient, HybridClient
from .dedup import DedupIndex
from .frontmatter import render
from .links import has_min_links
from .naming import canonical_key, slug, wikilink
from .ollama_client import OllamaClient
from .provenance import content_sha256, footnote
from .schema import Schema
from .store import VectorStore, normalize_rows, top_k_cosine


def build_client(cfg: config.Config):
    """Pick the generation backend from config. Embeddings are always local
    (Ollama); only generation can be routed to a cloud model."""
    ollama = OllamaClient(cfg.ollama_url, cfg.gen_model, cfg.embed_model)
    if cfg.gen_provider == "cloud":
        if not (cfg.cloud_base_url and cfg.cloud_model and cfg.cloud_api_key):
            raise SystemExit(
                "WIKI_GEN_PROVIDER=cloud needs WIKI_CLOUD_BASE_URL, "
                "WIKI_CLOUD_MODEL and WIKI_CLOUD_API_KEY to be set."
            )
        cloud = CloudClient(cfg.cloud_base_url, cfg.cloud_model, cfg.cloud_api_key,
                            json_mode=cfg.cloud_json_mode)
        return HybridClient(embed_client=ollama, gen_client=cloud)
    return ollama


def _confirm_same(client, a, a_summary, b, b_summary) -> bool:
    """LLM gate for embedding dedup. Any error → not same (never merge on doubt)."""
    try:
        verdict = client.generate_json(
            prompts.same_entity_prompt(a, a_summary, b, b_summary),
            prompts.SAME_ENTITY_SYSTEM,
        )
        return bool(verdict.get("same"))
    except Exception:
        return False


def _as_float(value, default: float = 0.0) -> float:
    """Coerce a model-supplied field to float. Qwen sometimes returns numbers as
    strings (e.g. salience "0.9"); a bare float() would raise and abort the run."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _load_schema(cfg: config.Config) -> Schema:
    path = os.path.join(cfg.vault, "SCHEMA.md")
    with open(path, encoding="utf-8") as f:
        return Schema.from_schema_md(f.read())


def _entity_path(cfg: config.Config, name: str) -> str:
    return os.path.join(cfg.vault, "entities", f"{slug(name)}.md")


def select_linked_targets(names, broken_targets):
    """Store entities whose slug is linked from a page but which have none.

    --min-sources excludes a sub-threshold entity as a page AND as a link
    candidate, so its bridges vanish silently. These are often the
    interesting ones: on the real vault 2026-08-02 a-barrel-of-intelligence
    bridged to claude-xai-ammonia-research and norway-s-ai-research-centers-
    investment, both single-source.
    """
    by_slug = {slug(n): n for n in names}
    return {by_slug[t] for t in broken_targets if t in by_slug}


def select_missing_pages(names, record_for, page_worthy, path_for,
                         exists=os.path.exists):
    """Entities that warrant a page but have none on disk.

    Pass 2 only visits entities *touched* by this run's extraction, so an
    entity whose source was already in the ledger never gets a page even
    when it qualifies. Observed 2026-08-02: a killed-and-restarted backfill
    left 644 multi-source entities page-less and 1276 links dangling.
    """
    missing = set()
    for name in names:
        record = record_for(name)
        if record is None or not page_worthy(record):
            continue
        if not exists(path_for(name)):
            missing.add(name)
    return missing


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


def run(limit: int | None, dry_run: bool, full: bool = False,
        cfg=None, client=None, store=None, min_sources: int | None = None,
        rewrite_missing: bool = False, include_linked: bool = False) -> None:
    cfg = cfg or config.load()
    schema = _load_schema(cfg)
    client = client or build_client(cfg)
    store = store or VectorStore(cfg.index_db)

    raw_glob = os.path.join(cfg.vault, "raw", "**", "*.md")
    sources = sorted(glob.glob(raw_glob, recursive=True))
    mode = "full" if full else "incremental"
    cap = f", batch of {limit}" if limit else ""
    print(f"compiling ({mode}{cap}) over {len(sources)} raw sources from {cfg.vault}/raw")

    # Pass 1: extract NEW/CHANGED sources only (sha ledger). Records persist so a
    # later run can relate against entities it didn't re-read this run.
    # `limit` caps the number of sources actually PROCESSED (post-skip), so
    # repeated runs walk the corpus in batches instead of re-targeting the head.
    # In-memory near-neighbour index for embedding-based dedup, seeded from the
    # persisted set so a new batch dedups against everything compiled so far.
    dedup = DedupIndex.from_store(store) if cfg.dedup_enabled else None
    indexed = set(dedup.names) if dedup is not None else None

    touched: set[str] = set()
    skipped = unchanged = processed = 0
    if rewrite_missing:
        # Repair mode: no extraction at all. The entities already exist in
        # the store; only their pages are absent. Re-reading the corpus
        # would cost hours of API calls to learn nothing new.
        print('  rewrite-missing: skipping extraction')
        sources = []
    for src in sources:
        if limit and processed >= limit:
            break
        with open(src, encoding="utf-8") as f:
            text = f.read()
        rel = os.path.relpath(src, cfg.vault)
        sha = content_sha256(text)
        if not full and store.source_hash(rel) == sha:
            unchanged += 1
            continue
        processed += 1
        try:
            result = client.generate_json(
                prompts.extract_prompt(text, list(schema.tags)), prompts.EXTRACT_SYSTEM
            )
        except Exception as e:  # malformed JSON, timeout, etc. — skip, keep going
            skipped += 1
            print(f"  SKIP extract {rel}: {type(e).__name__}")
            continue
        for item in result.get("items", []):
            try:
                name = item.get("name", "").strip()
                if not name:
                    continue
                # Dedup: merge casing/whitespace variants into the first-seen
                # entity (e.g. "Vector Database" / "vector database"). The key is
                # conservative; skip the lookup if it is empty so empty keys can
                # never become a merge sink.
                key = canonical_key(name)
                canonical = store.record_for_canonical(key) if key else None
                if canonical:
                    name = canonical
                prev = store.get_record(name)
                # Keep the first-seen summary on a merge; only fall back to the
                # new item's summary when we have none yet.
                summary = (prev["summary"] if prev else "") or item.get("summary") or ""
                vec = client.embed(f"{name}: {summary}")
                # Embedding-based dedup: for a genuinely NEW entity (no exact
                # canonical match), scan the nearest existing entities above the
                # threshold and merge into the FIRST one the LLM confirms is the
                # same (reusing its stored vector — no second embed). We check
                # several candidates, not just the top-1: the embedder does not
                # cleanly rank a true duplicate above merely-related neighbours.
                if prev is None and dedup is not None:
                    for cand_name, score in dedup.nearest_k(vec, cfg.dedup_candidates,
                                                            exclude=name):
                        if score < cfg.dedup_threshold:
                            break
                        crec = store.get_record(cand_name)
                        if crec is not None and _confirm_same(
                                client, name, summary, cand_name, crec["summary"]):
                            print(f"  dedup: '{name}' -> '{cand_name}' (cos {score:.2f})")
                            name, prev, vec = cand_name, crec, crec["vec"]
                            summary = prev["summary"] or summary
                            break
                tags = sorted(set(prev["tags"] if prev else []) | set(item.get("tags", [])))
                srcs = sorted(set(prev["sources"] if prev else []) | {rel})
                central = bool(prev and prev["central"]) or _as_float(item.get("salience")) >= 0.6
                store.upsert_record(name, vec, summary, tags, srcs, central)
                if dedup is not None and name not in indexed:
                    dedup.add(name, vec)
                    indexed.add(name)
                touched.add(name)
            except Exception as e:  # one malformed item must not abort the source/batch
                print(f"  SKIP item {item.get('name', '?')!r} in {rel}: {type(e).__name__}")
                continue
        store.set_source_hash(rel, sha)
        print(f"  extracted {len(result.get('items', []))} from {rel}")

    # Pass 2: relate ONLY touched entities, against the FULL persisted set.
    # Matrix loaded once; stored vectors reused (no re-embed, no O(n^2) DB I/O).
    names, matrix = store.all_vectors()
    nmatrix = normalize_rows(matrix)   # normalize the corpus ONCE, reuse per entity
    row = {n: i for i, n in enumerate(names)}

    def page_worthy(record) -> bool:
        return schema.should_create_page(
            len(record["sources"]), record["central"], min_sources
        )

    # Records are read-only in this pass; cache so a popular neighbour that
    # recurs across many entities is decoded once, not per occurrence.
    rec_cache: dict = {}

    def cached_record(n):
        if n not in rec_cache:
            rec_cache[n] = store.get_record(n)
        return rec_cache[n]

    forced: set[str] = set()
    if rewrite_missing:
        touched = select_missing_pages(
            names, cached_record, page_worthy, lambda n: _entity_path(cfg, n)
        )
        if include_linked:
            # Local imports: lint is a sibling entry point, not a dependency
            # of the compile path, and this keeps it that way.
            from .lint import collect_pages
            from .links import find_broken_links
            broken = {t for _, t in find_broken_links(collect_pages(cfg.vault))}
            forced = select_linked_targets(names, broken)
            touched |= forced
            print(f'  include-linked: {len(forced)} linked target(s)')
        print(f'  rewrite-missing: {len(touched)} page(s) to write')

    written = 0
    for name in sorted(touched):
        rec = cached_record(name)
        # `forced` holds entities that fail the threshold but are LINKED TO
        # by a page that passed it — writing them turns a dangling bridge
        # into a real graph edge.
        if rec is None or (name not in forced and not page_worthy(rec)):
            continue  # sub-threshold entities stay in the store, no page yet
        i = row.get(name)
        if i is None:
            continue
        # Gather page-worthy neighbours (in descending similarity order), then
        # label them all in ONE batched call (collapses O(K) calls to O(1)).
        neighbours = top_k_cosine(matrix[i], nmatrix, cfg.top_k * 2 + 1,
                                  matrix_normalized=True)
        candidates = []          # [(cand_name, cand_summary)] in similarity order
        cand_rank = {}           # cand_name -> rank (0 = nearest) for re-ordering
        for j, _ in neighbours:
            cand = names[j]
            if cand == name or cand in cand_rank:
                continue
            crec = cached_record(cand)
            # Under --include-linked a sub-threshold entity may still be a
            # link candidate: dropping it here is what silently deletes the
            # cross-domain bridges the filter was never meant to touch.
            if crec is None or (not include_linked and not page_worthy(crec)):
                continue
            cand_rank[cand] = len(candidates)
            candidates.append((cand, crec["summary"]))

        links = []
        if candidates:
            try:
                verdict = client.generate_json(
                    prompts.relate_batch_prompt(name, rec["summary"], candidates,
                                                sorted(schema.predicates)),
                    prompts.RELATE_BATCH_SYSTEM,
                )
            except Exception as e:  # bad response — entity still gets a page, no links
                print(f"    skip relate {name}: {type(e).__name__}")
                verdict = {}
            # Keep one link per target (dedup), ordered by neighbour similarity
            # (not the model's arbitrary order), then cap at top_k.
            picked = {}
            for rel in verdict.get("relations", []):
                target = (rel.get("target") or "").strip()
                if target not in cand_rank or target in picked:
                    continue  # invented/garbled or duplicate target
                pred = schema.coerce_predicate(rel.get("predicate", ""))
                picked[target] = (target, pred, rel.get("statement", ""))
            ordered = sorted(picked.values(), key=lambda t: cand_rank[t[0]])
            links = ordered[:cfg.top_k]
        _write_entity(cfg, name, rec["summary"], rec["tags"], rec["sources"], links, dry_run)
        written += 1
        print(f"  wrote entity '{name}' with {len(links)} relations")

    store.close()
    print(f"compile complete ({mode}): {written} pages written, {len(touched)} touched, "
          f"{unchanged} unchanged, {skipped} skipped")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile raw sources into the wiki.")
    ap.add_argument("--limit", type=int, default=None, help="cap number of sources")
    ap.add_argument("--dry-run", action="store_true", help="do not write pages")
    ap.add_argument("--min-sources", type=int, default=None, metavar="N",
                    help="only write pages for entities in >=N sources, ignoring "
                         "centrality. 87.7%% of entities appear in exactly one "
                         "source and cannot bridge anything; --min-sources 2 cuts "
                         "page-writing by ~88%% with no loss of cross-domain links.")
    ap.add_argument("--include-linked", action="store_true",
                    help="keep sub-threshold entities as link candidates, and "
                         "(with --rewrite-missing) give a page to anything an "
                         "existing page links to. Preserves single-source "
                         "bridges that --min-sources would otherwise drop.")
    ap.add_argument("--rewrite-missing", action="store_true",
                    help="write only pages that are absent from disk, without "
                         "re-extracting any source. Repairs entities that were "
                         "never touched because their source was already in the "
                         "ledger. Honours --min-sources.")
    ap.add_argument("--full", action="store_true",
                    help="reprocess every source, ignoring the unchanged-source ledger")
    args = ap.parse_args()
    run(args.limit, args.dry_run, full=args.full, min_sources=args.min_sources,
        rewrite_missing=args.rewrite_missing, include_linked=args.include_linked)


if __name__ == "__main__":
    main()
