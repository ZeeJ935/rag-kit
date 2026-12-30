"""Chunking. Token counts here are word counts, so sizes are easy to read."""

import pytest

from rag.ingest.chunk import Chunker, chunk_all, load_chunks
from rag.ingest.extract import Block, ParsedDocument, save_parsed


def words(text: str) -> int:
    return len(text.split())


def chunker(target=30, maximum=40, version=1):
    return Chunker(words, target=target, maximum=maximum, version=version)


def heading(text, level=1):
    return Block("heading", level, text, None, None)


def para(text, page=None):
    return Block("text", 0, text, page, page)


def sentences(n, tag="w"):
    """n sentences of five words each."""
    return " ".join(f"{tag}{i} one two three four." for i in range(n))


def doc(*blocks, doc_id="s/a.md", title="Guide"):
    return ParsedDocument(doc_id, "s", title, 0, list(blocks))


def body_words(chunks):
    return " ".join(c.text for c in chunks).split()


def test_tiny_document_is_one_chunk_with_its_path():
    [chunk] = chunker().chunk(doc(heading("Pay"), para("Paid monthly.")))
    assert (chunk.text, chunk.section_path, chunk.chunk_index) == ("Paid monthly.", ["Pay"], 0)
    assert chunk.embed_text == "Guide > Pay\n\nPaid monthly."


def test_a_document_of_headings_only_keeps_them():
    [chunk] = chunker().chunk(doc(heading("Contacts"), heading("Ask the finance team", 2)))
    assert "Ask the finance team" in chunk.text


def test_long_text_splits_at_sentences_without_loss_or_overlap():
    text = sentences(30)
    chunks = chunker().chunk(doc(heading("Rules"), para(text)))
    assert len(chunks) > 1
    assert body_words(chunks) == text.split()
    assert all(words(c.embed_text) <= 40 and c.tokens == words(c.embed_text) for c in chunks)
    assert all(c.text.endswith("four.") for c in chunks)


def test_a_single_endless_sentence_is_still_cut():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = chunker().chunk(doc(para(text)))
    assert body_words(chunks) == text.split()
    assert all(c.tokens <= 40 for c in chunks)


def test_a_table_that_fits_stays_whole():
    table = "| a | b |\n|---|---|\n| 1 | 2 |"
    chunks = chunker().chunk(doc(para(sentences(5)), Block("table", 0, table, None, None)))
    assert sum(table in c.text for c in chunks) == 1


def test_a_long_table_splits_by_rows_and_repeats_its_header():
    header = "| item | limit |\n|---|---|"
    rows = [f"| r{i} | {i} |" for i in range(40)]
    chunks = chunker().chunk(doc(Block("table", 0, "\n".join([header, *rows]), 3, 4)))
    assert len(chunks) > 1
    assert all(c.text.startswith(header) and c.tokens <= 40 for c in chunks)
    assert [line for c in chunks for line in c.text.splitlines()[2:]] == rows
    assert (chunks[0].page, chunks[0].page_end) == (3, 4)


def test_a_table_row_bigger_than_a_chunk_is_cut_not_dropped():
    cell = " ".join(f"c{i}" for i in range(100))
    chunks = chunker().chunk(doc(Block("table", 0, f"| a |\n|---|\n| {cell} |", None, None)))
    assert all(c.tokens <= 40 for c in chunks)
    assert {f"c{i}" for i in range(100)} <= set(body_words(chunks))


def test_sections_stay_apart_and_small_neighbours_are_joined():
    chunks = chunker().chunk(
        doc(
            heading("Travel"),
            heading("Air", 2),
            para("Economy."),
            heading("Rail", 2),
            para("Standard."),
            heading("Pay"),
            para(sentences(5, "p")),
        )
    )
    assert [c.section_path for c in chunks] == [["Travel"], ["Pay"]]
    assert chunks[0].text == "Air\n\nEconomy.\n\nRail\n\nStandard."


def test_a_very_long_section_path_never_pushes_a_chunk_over_the_limit():
    name = " ".join(["long"] * 30)
    chunks = chunker().chunk(doc(heading(name), heading(name, 2), para(sentences(8)), title=name))
    assert all(c.tokens <= 40 for c in chunks)


def test_ids_are_stable_and_a_shrunk_document_keeps_the_first_ones():
    long = chunker().chunk(doc(para(sentences(30))))
    short = chunker().chunk(doc(para(sentences(10))))
    assert len(short) < len(long)
    assert [c.chunk_id for c in short] == [c.chunk_id for c in long[: len(short)]]
    assert len({c.chunk_id for c in long}) == len(long)
    assert chunker(version=2).chunk(doc(para("x")))[0].chunk_id != short[0].chunk_id
    assert chunker().chunk(doc(para("x"), doc_id="s/b.md"))[0].chunk_id != short[0].chunk_id


def test_second_run_does_nothing_and_a_shrunk_file_is_replaced(tmp_path):
    cleaned, out = tmp_path / "clean", tmp_path / "chunks"
    save_parsed(cleaned, doc(para(sentences(30))), "a")
    assert chunk_all(cleaned, out, chunker()).processed == ["s/a.md"]
    before = load_chunks(out, "s/a.md")
    assert chunk_all(cleaned, out, chunker()).processed == []
    save_parsed(cleaned, doc(para(sentences(3))), "b")
    chunk_all(cleaned, out, chunker())
    after = load_chunks(out, "s/a.md")
    assert len(after) == 1 < len(before)
    assert after[0].chunk_id == before[0].chunk_id


@pytest.mark.slow
def test_real_tokenizer_respects_the_limit():
    from rag.ingest.chunk import default_chunker

    real = default_chunker()
    chunks = real.chunk(doc(heading("Rules"), para(sentences(400))))
    assert all(c.tokens <= 400 for c in chunks)
    assert sum(c.tokens > 200 for c in chunks) >= len(chunks) - 1
