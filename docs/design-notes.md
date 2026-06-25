# aios-wiki — Design Notes

Captured 2026-06-24. Background reasoning behind the Karpathy-style wiki + the
Qwen relation engine, the role of vectorization, the complexity profile, and
how formal ontologies fit. This is a living design doc, not a changelog.

## 1. System at a glance

- **Two vaults** on the data SSD (`/mnt/data/vaults`):
  - `aios-context/` — the PARA knowledge hub (git clone, ~9,200 notes).
  - `aios-wiki/` — the "compile once, query forever" wiki. `raw/articles/hub`
    is a read-only symlink to the hub's `2-areas/`; that hub IS the raw corpus.
- **Engine** (`wiki-engine/`): extract → embed → index → relate → write, + lint.
  Models via Ollama on `.16`: `qwen3:8b` (generation), `nomic-embed-text` (768d).
- **Hermes (.25)** mounts the wiki over SSHFS (wiki RW, raw RO).

## 2. Why "compile once, query forever" (vs RAG)

Classic RAG re-discovers knowledge on *every* query: embed the question,
retrieve chunks, stuff the prompt, synthesize. The cost and the synthesis are
paid per query, and nothing accumulates.

This wiki inverts it: knowledge is **compiled once** into cross-referenced
pages (entities/concepts/comparisons), contradictions flagged, links built. A
query then *reads pre-synthesized pages* — no retrieval-and-resynthesis loop.
The graph is the durable asset; queries are cheap reads against it.

## 3. Vectorization — where and why

Embeddings are used at **build time as a candidate generator**, not at query
time as a retrieval index. Concretely:

- **Index pass:** each extracted entity is embedded (`"{name}: {summary}"`) and
  its vector stored (`VectorStore`, SQLite BLOB).
- **Relate pass:** for each entity we take its **top-K nearest neighbours by
  cosine** and send *only those candidates* to Qwen to label the relationship.

So vectors do **recall** (which entities might be related); the LLM does
**precision + labelling** (are they related, and how). We deliberately do **not**
embed raw chunks for query-time retrieval — that would be RAG, which this design
is consciously replacing.

## 4. Complexity — how we avoid O(n²)

The naive "relate everything" is O(n²) LLM calls — fatal at 9k+ entities.

| Step | Naive | Here |
|------|-------|------|
| LLM relating | O(n²) calls | **O(n·K)** — K≈8 candidates per entity, from vectors |
| Recall (cosine) | O(n²) | O(n²) FLOPs, but a vectorised numpy matmul; matrix loaded **once** |
| Re-embedding | per pass | stored vectors **reused** (no re-embed in relate pass) |

The LLM cost — the only expensive axis — is reduced from quadratic to **linear
in entities × candidates** by the vector candidate-gen. The remaining O(n²) is
the cosine recall, which is cheap in FLOPs (numpy) up to ~100k vectors.

**Known wart fixed (2026-06-24):** the relate pass previously re-embedded each
entity and reloaded the entire vector table from SQLite *per entity* — that's
O(n²) DB I/O and redundant embedding. Now: load the matrix once, reuse stored
vectors.

**Upgrade path when n outgrows brute-force cosine:** swap the recall for an ANN
index — `pgvector` HNSW/IVFFlat (the `catalyze-postgres` container already has
the extension), or `hnswlib`/`faiss`/`sqlite-vec`. The `VectorStore` API was
kept thin so this is a drop-in; nothing else changes.

## 5. Ontologies for drift (tag *and* relation)

Observed drift: Qwen invents tags outside the taxonomy (e.g. `technology`) and
free-form relation predicates (`depends-on`, `complements`, `relates-to`).

Reflections:

- **Relation-drift matters more than tag-drift.** Free-text predicates make the
  graph un-queryable. A **controlled predicate set** is the highest-leverage fix
  for a system whose purpose is *relating* entities — verbs over nouns.
- **Ontologies also buy dedup + disambiguation** (`altLabel`s collapse "PSV" /
  "pressure safety valve" / "relief valve") and **formal contradiction checks**
  (reasoner/SHACL) that can back the `contested:`/`contradictions:` fields.
- **Coverage mismatch — the sharp caveat.** Today's corpus is ~80% agentic-AI /
  LLM / software. An Oil & Gas ontology constrains *none* of that. Ontologies
  discipline the **industrial** areas (`thermodynamics`, `process-equipment`,
  `process-simulation`, `lean-manufacturing`); the AI bulk needs a different
  module (e.g. the Computer Science Ontology, CSO). This is **per-domain
  modules**, not one switch.

Real ontologies by domain (adopt **modular subsets**, not the whole thing):

- **Oil & Gas / process plants:** ISO 15926 (+ POSC Caesar RDL) — powerful but
  heavyweight; Energistics WITSML/PRODML/RESQML; PPDM (upstream data).
- **Energy / grid:** CIM (IEC 61970/61968); SAREF + SAREF4ENER.
- **Manufacturing:** ISA-95 / IEC 62264; Industrial Ontologies Foundry (IOF,
  BFO-grounded — the serious current effort).
- **Cross-cutting:** QUDT (units/quantities); BFO (ISO/IEC 21838) upper ontology.
- **AI / software:** Computer Science Ontology (CSO).

**LLM ↔ formal-ontology impedance.** LLMs map fuzzily; they do not respect
strict OWL semantics. An 8B local model will not reliably ground to a formal
ontology by prompt instruction alone — you need an explicit grounding step.

**Recommended path (cheap → rich):**

1. **Controlled predicate vocabulary** in `SCHEMA.md` + lint check. *(Done — see §6.)*
2. **Embedding-based grounding** — embed ontology class label+definition into
   the *same* vector index; link each entity to its nearest class above a
   threshold; LLM only confirms. Reuses the embedder + store we already have.
   No-match → flag for review (same mechanism as UNKNOWN-TAGS today).
3. **Modular adoption** — IOF Core + QUDT for industrial, CSO for AI; `SCHEMA.md`
   stays a small upper vocabulary that points at these modules per area.

Treat ontologies as **closed-world constraints applied at compile via
grounding**, not as a formal layer to reason over. Keep `raw/`/`inbox` free-text;
grounding happens at compile, never at capture.

## 6. Decisions implemented

- **Controlled predicate vocabulary** (§5 step 1): `predicates` list in
  `SCHEMA.md`; Qwen must choose from it; out-of-vocab predicates are coerced to
  `related-to` at compile and flagged by lint.
- **Relate-pass efficiency** (§4): reuse stored vectors, load the cosine matrix
  once — removes the O(n²) DB reloads and the redundant re-embedding.
- **Incremental compile**: a source ledger (`raw path → sha256`) in the index DB
  skips unchanged sources — a re-run does zero LLM work on unchanged input.
  Entity *records* (summary/tags/sources/central) persist, so a later run relates
  a NEW entity against EXISTING ones without re-reading their sources. Only
  *touched* entities are (re)written. `--full` forces a complete reprocess.
  Page-creation threshold (≥2 sources, or central) is now enforced across runs
  via the accumulated `sources` set. **The nightly cron is now incremental.**
  - *Note:* across separate incremental runs, an existing page is not re-related
    when a new neighbour appears — but Obsidian's backlinks surface the new→old
    edge in graph view, so the connection is still visible. A from-scratch
    `--full` run relates everything against the complete set.

## 6b. Batched relate, cloud generation, batch-walk (2026-06-25)

After a string-`salience` crash killed the cold build at 24% (one un-coerced
field aborted the whole run), three changes — built TDD, validated on a real
local-Qwen run in an isolated vault:

- **Batched relate.** Pass 2 now issues **one** LLM call per entity covering all
  ~K neighbours (`relate_batch_prompt` → `{"relations":[…]}`), replacing the
  per-pair inner loop. LLM calls drop from ~O(n·K) to ~O(n) — the decisive cost
  *and* wall-clock lever (≈12× fewer relate calls). Targets are re-validated
  against the candidate set, so a hallucinated target is dropped.
- **Per-item resilience.** The extract loop wraps each item in try/except and
  coerces numeric fields (`_as_float`) — one malformed item can no longer abort a
  source or the batch (mirrors the existing per-source guard).
- **Hybrid cloud generation.** `CloudClient` (OpenAI-compatible `/chat/completions`)
  + `HybridClient` route **generation** to GLM-5.2 / Haiku while **embeddings stay
  local** (free nomic). Selected via `WIKI_GEN_PROVIDER=cloud` + base_url/model/key.
  An 8B local model is too weak for extraction/relation quality at this scale.
- **Batch-walk.** `--limit N` now caps *processed* (post-skip) sources, so repeated
  runs walk the corpus in batches (`deploy/run-batch.sh`, default 2000) — each
  batch writes its pages and stops for inspection before more compute/cost.

**Entity duplication — partially fixed (conservative dedup), acronym case still open.**
A real run produced both `retrieval-augmented-generation.md` and
`retrieval-augmented-generation-rag.md` for one concept, plus `Vector Database`
vs `vector database`. Shipped fix: a `canonical` key (`naming.canonical_key`) +
`store.record_for_canonical` merge variants into the first-seen record at pass-1
upsert (sources accumulate, first-seen summary kept).

The key is deliberately **conservative — lowercase + whitespace only**. A
code-review pass proved that the original aggressive version (strip parentheticals
+ punctuation) silently *corrupted* data: `Model (training)`/`Model (inference)`,
`C++`/`C#`, and any all-punctuation name (→ empty key, an unbounded merge sink)
all fused into one page. A false merge is far worse than a missed one, so the key
now collapses only casing/whitespace. Verified: `Vector Database`/`vector database`
merge to one page carrying both sources; distinct disambiguated entities stay
separate; lint clean.

**Still open — acronym↔expansion** (`RAG (Retrieval-Augmented Generation)` vs the
bare expansion): unmergeable by string rules without risking false merges. Proper
fix is **embedding-similarity + LLM-confirm** at upsert (nearest existing vector
above a threshold, model confirms same-entity → merge/alias), or a human-curated
alias table in `SCHEMA.md`. The `canonical` column is the seam for either.

Other review fixes folded in: batched-relate links now dedup targets and follow
neighbour-similarity order (not model emit order); lenient JSON parsing
(`jsonparse.loads_lenient`, shared by both clients) replaces a greedy first-to-last
brace regex; cloud `response_format` is config-gated (`WIKI_CLOUD_JSON_MODE`) for
endpoints that reject it; pass-2 caches records and normalizes the corpus matrix
once instead of per entity.

## 6c. Embedding-based dedup — built, works when enabled, OFF by default (2026-06-25)

To catch the acronym↔expansion dups conservative `canonical_key` can't (§6b),
added embedding dedup: a new entity's nearest existing entities (in-memory
`DedupIndex`, seeded from the store, vectorized cosine — no per-entity DB scan)
are checked against an **LLM same-entity gate** (`prompts.same_entity_prompt`)
before merging. The gate makes false merges structurally impossible regardless of
threshold; the embedding only decides *whom to ask about*. The new entity's
upsert embedding is reused (no extra embed); a confirmed merge reuses the
existing vector.

**Measured reality (nomic-embed-text) — the embedding is a weak recall signal.**
On the smoke corpus:

| pair | kind | cos(name+summary) | cos(name only) |
|------|------|------|------|
| `RAG` ↔ `Retrieval-Augmented Generation` | SAME | 0.74 | 0.84 |
| `Vector Database` ↔ `vector database` | SAME | — | 0.37 |
| `LLM Agent` ↔ `large language model` | different | — | 0.39 |
| `Ollama` ↔ `LLM Agent` | different | — | 0.96 |
| `Vector Database` ↔ `RAG` | different | 0.76 | 0.89 |

The true duplicate (RAG, 0.74) scores **below** unrelated-but-related pairs
(0.76–0.96), and is often **not** the top-1 neighbour. Consequences baked into
the design: (1) check the **top-K** candidates above threshold, not top-1; (2) a
threshold low enough to catch real dups (~0.72) sweeps in many related pairs, so
the LLM gate fires up to K times per new entity — roughly **O(n·K) extra
same-entity calls**, likely the build's largest LLM cost (≈$15–20 on GLM/Haiku
for the full corpus, tiny prompts).

**Verdict:** functional and safe (a real run merged `RAG`/`Retrieval-Augmented
Generation` with zero false merges — the Qwen gate held), but the cost/recall
tradeoff is poor with this embedder, so it is **off by default** (`WIKI_DEDUP=0`).
Enable per run with `WIKI_DEDUP=1` (tune `WIKI_DEDUP_THRESHOLD`,
`WIKI_DEDUP_CANDIDATES`). The reliable, near-free alternative for a known
acronym set is a curated **alias table** in `SCHEMA.md` — deterministic, no LLM,
no false-merge risk. A better STS/entity-tuned embedder would also raise recall.

## 7. Open / future

- ANN recall index (pgvector HNSW) when entity count outgrows brute-force cosine.
- Ontology grounding seam (§5 step 2) + first domain module (IOF Core or CSO).
- Tag-drift filter at write time (mirror of the predicate coercion).
- Optional: re-relate the K nearest existing pages of each new entity, to make
  backlinks bidirectional on disk rather than only in Obsidian's graph view.
