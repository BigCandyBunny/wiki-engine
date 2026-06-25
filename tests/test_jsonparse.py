"""Lenient JSON parsing must recover the FIRST complete JSON value even when a
model wraps it in prose or emits stray/extra braces — the greedy first-to-last
brace regex it replaces failed both cases."""
import pytest

from wiki_engine.jsonparse import loads_lenient


def test_plain_json():
    assert loads_lenient('{"related": true}') == {"related": True}
    assert loads_lenient('[1, 2, 3]') == [1, 2, 3]


def test_json_wrapped_in_prose():
    assert loads_lenient('Sure!\n{"a": 1}\nHope that helps') == {"a": 1}


def test_prose_with_stray_brace_before_real_json():
    # a brace in the prose must not corrupt the captured span
    assert loads_lenient('use { like this }: {"ok": 1}') == {"ok": 1}


def test_two_json_values_returns_the_first():
    assert loads_lenient('{"first": 1}\n{"second": 2}') == {"first": 1}


def test_no_json_raises():
    with pytest.raises(ValueError):
        loads_lenient("no json here at all")
