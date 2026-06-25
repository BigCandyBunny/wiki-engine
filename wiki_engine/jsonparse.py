"""Lenient JSON extraction shared by the model clients.

Local and cloud models both occasionally wrap their JSON in prose or emit an
example brace before the real payload. A greedy `\\{.*\\}` regex spans from the
first brace to the LAST one, so stray/extra braces corrupt the capture. Instead
we scan for the first position where a complete JSON value decodes.
"""
from __future__ import annotations

import json

_DECODER = json.JSONDecoder()


def loads_lenient(text: str):
    """Parse the first complete JSON value in `text`, tolerating surrounding
    prose and trailing extra content. Raises ValueError if none is found."""
    s = (text or "").strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    for idx, ch in enumerate(s):
        if ch in "{[":
            try:
                obj, _ = _DECODER.raw_decode(s, idx)
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON value found in model response")
