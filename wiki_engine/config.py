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


def load() -> Config:
    return Config()
