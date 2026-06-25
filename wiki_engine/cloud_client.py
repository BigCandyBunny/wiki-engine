"""Cloud generation over an OpenAI-compatible chat endpoint + a hybrid wrapper.

Why hybrid: embeddings are cheap and free locally (nomic via Ollama), so there's
no reason to pay a cloud API for ~16k vectors. We swap ONLY the generation model
(extract/relate), where a capable model matters. This `CloudClient` speaks the
OpenAI `/chat/completions` shape, which covers GLM-5.2 (Z.ai/bigmodel), Claude
Haiku via Anthropic's compat endpoint, and OpenRouter — base_url/model/key only.
"""
from __future__ import annotations

import json
import re

import requests

_JSON = re.compile(r"\{.*\}|\[.*\]", re.DOTALL)


class CloudClient:
    def __init__(self, base_url: str, model: str, api_key: str,
                 timeout: int = 120, temperature: float = 0.2):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature

    def generate_json(self, prompt: str, system: str | None = None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json"}
        r = requests.post(f"{self.base_url}/chat/completions",
                          json=payload, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        return _parse_json(content)


class HybridClient:
    """embed -> local client; generate_json -> cloud client. Exposes the same
    two-method interface `compile.run()` already depends on."""

    def __init__(self, embed_client, gen_client):
        self._embed = embed_client
        self._gen = gen_client

    def embed(self, text: str):
        return self._embed.embed(text)

    def generate_json(self, prompt: str, system: str | None = None):
        return self._gen.generate_json(prompt, system)


def _parse_json(text: str):
    """Parse the first JSON value, tolerating prose the model wraps around it."""
    cleaned = (text or "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = _JSON.search(cleaned)
        if not m:
            raise
        return json.loads(m.group(0))
