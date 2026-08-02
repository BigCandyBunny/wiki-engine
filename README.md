# wiki-engine

Compiles a corpus of Markdown notes into **aios-wiki**: a Karpathy-style
"compile once, query forever" knowledge graph, browsable in Obsidian.

It reads the [`aios-context`](https://github.com/BigCandyBunny/aios-context) hub —
~9,300 one-paragraph article cards — extracts the entities in each, works out how
they relate, and writes one page per entity with typed, justified links back to
its sources.

The point is **not retrieval**. `aios-context` already answers *"what do I know
about X"* in ~84 ms with grep, and its whole index fits in a single large context
window, so no RAG layer can improve on it. This answers the other question:
***what connects X and Y that I hadn't noticed*** — which is the one grep cannot.

```markdown
# Thermal Management
> tags: computing-backend, engineering
> sources: raw/articles/hub/ai-ml/hotter-than-a-hot-tub-45c-liquid-cooling-breakthrough.md

The discipline of controlling heat in high-performance computing systems.

## Related
- [[liquid-cooling-at-45-c]] — **implements** — …provides a breakthrough method for
  controlling heat in high-performance computing systems.
- [[high-performance-ai-machines]] — **enables** — …to operate effectively by
  controlling the heat they generate.
- [[vertiv]] — **related-to** — …a company known for data center cooling.
```

## How it works

Two passes over the corpus, both incremental.

1. **Extract** — for each new/changed source (SHA ledger), the model returns the
   entities it mentions. Each is embedded locally and upserted into a SQLite +
   numpy vector store.
2. **Relate & write** — for each *touched* entity, take its nearest neighbours by
   cosine, ask the model in one batched call how they relate, keep the best `top_k`
   in similarity order, and write the page.

Embeddings are **always local** (`nomic-embed-text`). Only generation can be
routed to a cloud endpoint, because generation is the expensive half.

## Install

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests/          # 65 tests, ~1s
```

## Use

```bash
# Walk the corpus in inspectable batches (recommended first)
bash deploy/run-batch.sh

# Or drive it directly
.venv/bin/python -m wiki_engine.compile --limit 50
.venv/bin/python -m wiki_engine.lint
```

| Flag | Effect |
| --- | --- |
| `--limit N` | Process at most N sources this run. Repeat to walk the corpus. |
| `--dry-run` | Report what would be written; write nothing. |
| `--full` | Reprocess every source, ignoring the unchanged-source ledger. |
| `--min-sources N` | Only write pages for entities in ≥N sources, **ignoring centrality**. |
| `--include-linked` | Keep sub-threshold entities as link candidates, and (with `--rewrite-missing`) give a page to anything an existing page links to. |
| `--rewrite-missing` | Write only pages absent from disk. No extraction at all. |

### Choosing a threshold

`--min-sources` exists because **87.7% of entities appear in exactly one source**,
and a single-source entity bridges nothing. On the reference corpus that filter cut
page-writing from ~16,000 pages to ~3,700.

It has a cost that is easy to miss: a sub-threshold entity is dropped as a page
*and* as a **link candidate**, so filtered pages silently lose their single-source
relations — often the most interesting ones. `--include-linked` buys them back.

`--rewrite-missing` repairs a specific failure: pass 2 only visits entities touched
by *this run's* extraction, so if a compile is interrupted and restarted, entities
whose sources are already in the ledger never get pages. Repairing that way costs
minutes; `--full` would cost hours to re-learn what the store already holds.

## Configuration

Everything is environment-overridable (`wiki_engine/config.py`). Keep credentials
in a file outside the repo, e.g. `~/.config/wiki-engine.env`, mode `600`.

| Variable | Default | Notes |
| --- | --- | --- |
| `WIKI_VAULT` | `/mnt/data/vaults/aios-wiki` | Vault root; `raw/` is the corpus. |
| `WIKI_INDEX_DB` | `<vault>/.index/vectors.db` | Lives in the vault so it travels with the data. |
| `OLLAMA_URL` | `http://localhost:11434` | Embeddings, always local. |
| `WIKI_EMBED_MODEL` | `nomic-embed-text` | |
| `WIKI_GEN_MODEL` | `qwen3:8b` | Local generation. |
| `WIKI_GEN_PROVIDER` | `ollama` | `cloud` routes **generation** to an OpenAI-compatible endpoint. |
| `WIKI_CLOUD_BASE_URL` / `_MODEL` / `_API_KEY` | — | Required when provider is `cloud`. |
| `WIKI_CLOUD_JSON_MODE` | `1` | **Set `0` for models that reject `response_format: json_object`** (many free ones return HTTP 400). |
| `WIKI_TOP_K` | `8` | Max relations per page. |
| `WIKI_DEDUP` | `0` (off) | See below. |

### Why embedding dedup ships off

Measured on `nomic-embed-text`: cosine does **not** separate same-entity from
merely-related pairs — true duplicates can score *below* related ones. So it adds
model cost for unreliable recall. The conservative `canonical_key` merge (always on)
plus a curated alias table is the better tool. See `docs/design-notes.md` §6c.

## Local vs cloud generation

Measured on an RTX 3070 Ti laptop (8 GB) against ~9,300 sources:

| Route | Per page | Sustainable? |
| --- | --- | --- |
| Local `qwen3:8b` | ~26 s | **No** — 91 °C GPU / 94 °C CPU, thermal throttling within minutes |
| Cloud `z-ai/glm-5.1` | ~80 s | Yes, GPU idle |
| Cloud `ling-3.0-flash:free` | **~6 s** | Yes, GPU idle |

Model choice dominates everything else. A fast free model finished a full-corpus
compile in ~11 h at zero API cost with the GPU idle at ~50 °C; the same work locally
had previously died overnight at ~24% from heat.

`deploy/run-full-compile.sh` wraps a long run in `flock` (no overlapping compiles)
and `systemd-inhibit` (blocks idle/sleep/shutdown), so it survives on a laptop that
would otherwise suspend.

## Lint

```bash
.venv/bin/python -m wiki_engine.lint
```

Reports `BROKEN-LINK`, `ORPHAN`, `UNDER-LINKED`, `UNKNOWN-TAGS`, `OVERSIZED`.

**Read early output with care.** On a partially built graph, `BROKEN-LINK` and
`ORPHAN` measure *incompleteness*, not defects — pages legitimately link to entities
not yet compiled. At 51 pages the reference corpus showed 6.3 problems/page; at
4,225 pages it was 0.44. `UNKNOWN-TAGS` is the signal worth acting on, and it usually
means the taxonomy in `SCHEMA.md` is missing a domain the corpus actually covers.

## Layout

| Module | Role |
| --- | --- |
| `compile.py` | The two passes, page selection, page writing |
| `store.py` | SQLite vector store + numpy cosine search |
| `schema.py` | Controlled tag taxonomy, page-creation thresholds |
| `prompts.py` | Extraction and relation prompts |
| `ollama_client.py` / `cloud_client.py` | Local and OpenAI-compatible backends (+ hybrid) |
| `links.py` / `naming.py` / `frontmatter.py` | Wikilinks, slugs, YAML frontmatter |
| `jsonparse.py` | Lenient JSON extraction — models stray from strict JSON |
| `dedup.py` | Near-neighbour index for optional entity dedup |
| `provenance.py` | Content hashing, source footnotes |
| `lint.py` | Graph-integrity checks |

The vault it writes (`SCHEMA.md`, `templates/`, `entities/`, …) is a separate
artifact and is **derived** — losing it costs compute, not knowledge, so it is
regenerable from `aios-context` at any time.

## Requirements

Python 3.11+ (uses `X | None` syntax), `pyyaml`, `requests`, `pytest` for tests.
