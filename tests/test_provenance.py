from wiki_engine.provenance import content_sha256, footnote, source_changed


def test_sha256_is_stable_and_content_addressed():
    a = content_sha256("hello world")
    b = content_sha256("hello world")
    c = content_sha256("hello world!")
    assert a == b
    assert a != c
    assert len(a) == 64  # hex digest


def test_footnote_formats_raw_path_reference():
    assert footnote("raw/articles/foo.md") == "^[raw/articles/foo.md]"


def test_source_changed_compares_hash_to_recorded():
    text = "immutable source"
    h = content_sha256(text)
    assert source_changed(text, h) is False
    assert source_changed("tampered", h) is True
