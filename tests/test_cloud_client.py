"""Hybrid client: embeddings stay local (Ollama), generation goes to an
OpenAI-compatible cloud endpoint (GLM-5.2 / Haiku). No real network here —
the HTTP layer is faked."""
import json

import wiki_engine.cloud_client as cc
from wiki_engine.cloud_client import CloudClient, HybridClient


class FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _chat_payload(content):
    return {"choices": [{"message": {"content": content}}]}


def test_cloud_client_posts_and_parses_json(monkeypatch):
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return FakeResp(_chat_payload('{"items": [{"name": "X"}]}'))

    monkeypatch.setattr(cc.requests, "post", fake_post)
    client = CloudClient("https://api.example/v1", "glm-5.2", "secret-key")
    out = client.generate_json("hello", system="be terse")

    assert out == {"items": [{"name": "X"}]}
    assert captured["url"].endswith("/chat/completions")
    assert captured["json"]["model"] == "glm-5.2"
    # system + user messages both forwarded
    roles = [m["role"] for m in captured["json"]["messages"]]
    assert roles == ["system", "user"]
    assert captured["headers"]["Authorization"] == "Bearer secret-key"


def test_cloud_client_recovers_json_wrapped_in_prose(monkeypatch):
    def fake_post(url, json=None, headers=None, timeout=None):
        return FakeResp(_chat_payload('Sure!\n{"related": true}\nHope that helps'))

    monkeypatch.setattr(cc.requests, "post", fake_post)
    client = CloudClient("https://api.example/v1", "glm-5.2", "k")
    assert client.generate_json("p") == {"related": True}


def test_hybrid_delegates_embed_local_generate_cloud():
    calls = []

    class FakeEmbed:
        def embed(self, text):
            calls.append(("embed", text))
            return [0.5]

    class FakeGen:
        def generate_json(self, prompt, system=None):
            calls.append(("gen", prompt))
            return {"ok": True}

    h = HybridClient(embed_client=FakeEmbed(), gen_client=FakeGen())
    assert h.embed("hi") == [0.5]
    assert h.generate_json("p", system="s") == {"ok": True}
    assert calls == [("embed", "hi"), ("gen", "p")]
