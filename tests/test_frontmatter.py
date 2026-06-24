from wiki_engine.frontmatter import parse, render


def test_parse_no_frontmatter_returns_empty_meta_and_full_body():
    meta, body = parse("# Title\n\njust content\n")
    assert meta == {}
    assert body == "# Title\n\njust content\n"


def test_parse_extracts_yaml_block_and_body():
    text = "---\ntitle: Foo\ntype: entity\ntags:\n  - ai\n  - agents\n---\nBody line\n"
    meta, body = parse(text)
    assert meta["title"] == "Foo"
    assert meta["type"] == "entity"
    assert meta["tags"] == ["ai", "agents"]
    assert body == "Body line\n"


def test_render_roundtrips_through_parse():
    meta = {"title": "Bar", "type": "concept", "tags": ["llm"], "contested": True}
    out = render(meta, "Hello\n")
    meta2, body2 = parse(out)
    assert meta2 == meta
    assert body2 == "Hello\n"


def test_render_starts_with_frontmatter_delimiter():
    out = render({"title": "X"}, "body")
    assert out.startswith("---\n")
    assert "\n---\n" in out
