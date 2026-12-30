"""Extraction to blocks and Parquet."""

from pathlib import Path

import pytest

from rag.ingest.extract import Extractor, extract_all, load_parsed

PAGE = """---
title: "Travel Policy"
tags:
  - finance
---

## Flights

Book through [the travel portal](/travel/portal/), then keep **every** receipt.

### Upgrades

- Economy by default.
- Ask your manager first.

| Trip | Limit |
|------|-------|
| Short | 500 |
| Long | 1500 |
"""

NIST_SAMPLE = Path(__file__).parents[1] / "data" / "raw" / "nist" / "NIST.SP.800-145.pdf"


@pytest.fixture(scope="module")
def extractor():
    return Extractor(device="cpu")


def write(root: Path, name: str, content: str | bytes) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    return path


def test_markdown_structure_survives(tmp_path, extractor):
    doc = extractor.extract(write(tmp_path, "travel.md", PAGE), doc_id="s/travel.md", source="s")
    assert doc.title == "Travel Policy"
    assert [(b.level, b.text) for b in doc.blocks if b.kind == "heading"] == [(1, "Flights"), (2, "Upgrades")]
    paragraph = next(b.text for b in doc.blocks if b.kind == "text")
    assert paragraph == "Book through the travel portal, then keep every receipt."
    assert [b.kind for b in doc.blocks].count("list_item") == 2
    table = next(b.text for b in doc.blocks if b.kind == "table")
    assert "Short" in table and "1500" in table
    assert not any("tags:" in b.text for b in doc.blocks)
    assert all(b.page is None for b in doc.blocks)


def test_bad_files_are_reported_and_the_rest_are_saved(tmp_path, extractor):
    raw, out = tmp_path / "raw", tmp_path / "parsed"
    write(raw, "a-empty.md", "")
    write(raw, "b-corrupt.pdf", b"%PDF-1.7 not really a pdf")
    write(raw, "c-good.md", PAGE)
    report = extract_all("s", raw, out, extractor)
    assert report.extracted == ["s/c-good.md"]
    assert sorted(report.failed) == ["s/a-empty.md", "s/b-corrupt.pdf"]
    saved = load_parsed(out, "s/c-good.md")
    assert saved.title == "Travel Policy"
    assert saved.blocks == extractor.extract(raw / "c-good.md", doc_id="s/c-good.md", source="s").blocks


def test_second_run_extracts_only_what_changed(tmp_path, extractor):
    raw, out = tmp_path / "raw", tmp_path / "parsed"
    page = write(raw, "sub/a.md", PAGE)
    assert extract_all("s", raw, out, extractor).extracted == ["s/sub/a.md"]
    again = extract_all("s", raw, out, extractor)
    assert (again.extracted, again.skipped) == ([], ["s/sub/a.md"])
    page.write_text(PAGE.replace("1500", "2000"), encoding="utf-8")
    assert extract_all("s", raw, out, extractor).extracted == ["s/sub/a.md"]


@pytest.mark.slow
@pytest.mark.skipif(not NIST_SAMPLE.exists(), reason="sample corpus not downloaded")
def test_pdf_keeps_heading_levels_tables_and_pages(extractor):
    doc = extractor.extract(NIST_SAMPLE, doc_id="nist/sample.pdf", source="nist")
    headings = [b for b in doc.blocks if b.kind == "heading"]
    assert {1, 2} <= {b.level for b in headings}
    assert doc.pages > 1 and all(1 <= b.page <= doc.pages for b in doc.blocks)
    assert "cloud" in doc.title.lower()
