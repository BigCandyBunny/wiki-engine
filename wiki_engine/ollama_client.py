"""Thin Ollama client: embeddings + JSON generation.

IO seam — kept minimal so the pure logic above stays testable. qwen3 emits
<think>...</think> reasoning before its answer; we strip it before JSON parse.
"""
from __future__ import annotations

import json
import re

import requests

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON = re.compile(r"\{.*\}|\[.*\]", re.DOTALL)


class OllamaClient:
    def __init__(self, base_url: str, gen_model: str, embed_model: str, timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.gen_model = gen_model
        self.embed_model = embed_model
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        r = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.embed_model, "prompt": text},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["embedding"]

    def generate_json(self, prompt: str, system: str | None = None):
        """Generate and parse a JSON object/array. Uses Ollama's JSON mode.

        `/no_think` disables qwen3's reasoning so the response is compact JSON,
        which is both faster and far less likely to be malformed.
        """
        payload = {
            "model": self.gen_model,
            "prompt": prompt + "\n/no_think",
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
        }
        if system:
            payload["system"] = system
        r = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return _parse_json(r.json()["response"])


def _parse_json(text: str):
    """Strip qwen reasoning and parse the first JSON value found."""
    cleaned = _THINK.sub("", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = _JSON.search(cleaned)
        if not m:
            raise
        return json.loads(m.group(0))
