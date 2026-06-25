"""Runtime configuration, overridable by environment variables.

Defaults target this host (.16): Ollama on localhost, the wiki vault on the
data SSD. Hermes (.25) can point OLLAMA_URL at http://192.168.1.16:11434.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Config:
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    gen_model: str = os.environ.get("WIKI_GEN_MODEL", "qwen3:8b")
    embed_model: str = os.environ.get("WIKI_EMBED_MODEL", "nomic-embed-text")
    vault: str = os.environ.get("WIKI_VAULT", "/mnt/data/vaults/aios-wiki")
    # Vector index lives inside the vault so it travels with the data.
    index_db: str = os.environ.get(
        "WIKI_INDEX_DB", "/mnt/data/vaults/aios-wiki/.index/vectors.db"
    )
    top_k: int = int(os.environ.get("WIKI_TOP_K", "8"))
    # Embedding-based dedup: when a new entity's nearest existing entities clear
    # this cosine threshold, an LLM confirms whether they are the SAME entity
    # before merging. The threshold only gates WHEN to ask; the LLM is the gate.
    # OFF by default: measured on nomic-embed-text, cosine does NOT separate
    # same-vs-related entities (true duplicates can score BELOW related pairs),
    # so this adds LLM cost for unreliable recall. See design-notes §6c. Prefer
    # the conservative canonical_key merge (always on) + a curated alias table.
    dedup_enabled: bool = os.environ.get("WIKI_DEDUP", "0") != "0"
    dedup_threshold: float = float(os.environ.get("WIKI_DEDUP_THRESHOLD", "0.72"))
    dedup_candidates: int = int(os.environ.get("WIKI_DEDUP_CANDIDATES", "5"))

    # Generation provider: "ollama" (default, local qwen) or "cloud" (an
    # OpenAI-compatible endpoint — GLM-5.2 / Haiku). Embeddings stay local either
    # way. For cloud, set WIKI_CLOUD_BASE_URL, WIKI_CLOUD_MODEL, WIKI_CLOUD_API_KEY.
    gen_provider: str = os.environ.get("WIKI_GEN_PROVIDER", "ollama")
    cloud_base_url: str = os.environ.get("WIKI_CLOUD_BASE_URL", "")
    cloud_model: str = os.environ.get("WIKI_CLOUD_MODEL", "")
    cloud_api_key: str = os.environ.get("WIKI_CLOUD_API_KEY", "")
    # response_format=json_object: GLM-5.2 supports it; set 0 for endpoints that
    # reject it (e.g. Anthropic's OpenAI-compat layer for Haiku).
    cloud_json_mode: bool = os.environ.get("WIKI_CLOUD_JSON_MODE", "1") != "0"


def load() -> Config:
    return Config()
