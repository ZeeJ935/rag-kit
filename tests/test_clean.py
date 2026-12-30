"""Cleaning, hashing and duplicate handling."""

import pytest

from rag.ingest.clean import clean, clean_all, content_hash
from rag.ingest.extract import Block, ParsedDocument, load_parsed, save_parsed
from rag.registry import Registry


def block(text, kind="text", page=None, level=0):
    return Block(kind, level, text, page, page)


def doc(*blocks, doc_id="s/a.md", title="T", pages=0):
    return ParsedDocument(doc_id, "s", title, pages, list(blocks))


def texts(document):
    return [b.text for b in clean(document).blocks]


def test_markup_goes_and_the_words_stay():
    result = texts(
        doc(
            block('{{% alert title="Controlled Document" color="danger" %}}'),
            block('{{% details summary="Timely updates" %}} Reply within a day. {{% /details %}}'),
            block('{{< label name="Visibility: Audit" color="#E24329" >}}'),
            block('Add the {{< label name="Status::Done" color="#000" >}} label.'),
            block("Fish &amp; chips<br>on Fridays <!-- note to editors -->", kind="list_item"),
            block("General Channels {#random-room}", kind="heading", level=2),
            block("Set <your-name> here"),
        )
    )
    assert result == [
        "Controlled Document",
        "Timely updates Reply within a day.",
        "Visibility: Audit",
        "Add the Status::Done label.",
        "Fish & chips on Fridays",
        "General Channels",
        "Set <your-name> here",
    ]


def test_code_and_pdf_text_keep_their_markup():
    assert texts(doc(block("{{< ref >}}\n    x = 1", kind="code"))) == ["{{< ref >}}\n    x = 1"]
    assert texts(doc(block("a &amp; {{ b }}", page=1), doc_id="s/a.pdf")) == ["a &amp; {{ b }}"]


def test_whitespace_ligatures_and_table_padding():
    table = "| Trip      |   Limit |\n|-----------|---------|\n| Short     |     500 |"
    assert texts(doc(block("The  oﬃce\u00a0is\u00ad open"), block(table, kind="table"))) == [
        "The office is open",
        "| Trip | Limit |\n|---|---|\n| Short | 500 |",
    ]


def test_running_headers_and_rules_are_dropped_but_repeated_labels_stay():
    blocks = []
    for page in range(1, 11):
        blocks += [
            block(f"ACME Handbook page {page}", page=page),
            block("____________", page=page),
            block(f"Body of page {page}.", page=page),
            block("Discussion:", page=page),
            block(f"More body {page}.", page=page),
        ]
    result = texts(doc(*blocks, doc_id="s/a.pdf", pages=10))
    assert result.count("Discussion:") == 10
    assert "Body of page 3." in result
    assert not any("ACME" in t or "___" in t for t in result)


def test_hash_ignores_cosmetic_differences_only():
    one = clean(doc(block("Pay is  monthly.")))
    two = clean(doc(block("Pay is monthly."), doc_id="s/copy.md"))
    assert content_hash(one) == content_hash(two)
    assert content_hash(one) != content_hash(clean(doc(block("Pay is weekly."))))


def test_second_run_processes_nothing_and_copies_are_aliases(tmp_path):
    parsed, cleaned = tmp_path / "parsed", tmp_path / "clean"
    for doc_id, text in [("s/b-copy.md", "Same text."), ("s/a.md", "Same  text."), ("s/c.md", "Other.")]:
        save_parsed(parsed, doc(block(text), doc_id=doc_id), "1:x")
    save_parsed(parsed, doc(block("{{< youtube abc >}}"), doc_id="s/d-empty.md"), "1:x")
    with Registry(tmp_path / "r.db") as reg:
        report = clean_all(parsed, cleaned, reg)
        assert sorted(report.processed) == ["s/a.md", "s/b-copy.md", "s/c.md"]
        assert list(report.failed) == ["s/d-empty.md"]
        assert reg.canonical_of("s/b-copy.md") == "s/a.md"
        assert reg.job_counts()["pending"] == 2
        assert load_parsed(cleaned, "s/a.md").blocks[0].text == "Same text."

        again = clean_all(parsed, cleaned, reg)
        assert again.processed == []
        assert reg.job_counts()["pending"] == 2


@pytest.fixture
def reg(tmp_path):
    with Registry(tmp_path / "r.db") as registry:
        yield registry


def put(reg, doc_id, content_hash="h1", groups=("all",)):
    return reg.upsert_document(doc_id, tenant="t", source="s", content_hash=content_hash, acl_groups=groups)


def drain(reg):
    """Run every job as a worker would and return what was done."""
    done = []
    while job := reg.claim():
        extra = dict(chunk_count=2, chunking_version=1, embedding_model="m") if job.kind == "index" else {}
        reg.complete(job, **extra)
        done.append((job.kind, job.doc_id))
    return done


def test_a_copy_with_different_access_is_indexed_on_its_own(reg):
    put(reg, "s/a", groups=("hr",))
    put(reg, "s/b", groups=("all",))
    assert reg.canonical_of("s/b") is None
    assert drain(reg) == [("index", "s/a"), ("index", "s/b")]


@pytest.mark.parametrize("change", ["deleted", "edited", "restricted"])
def test_a_copy_takes_over_when_the_original_stops_matching(reg, change):
    put(reg, "s/a")
    put(reg, "s/b")
    put(reg, "s/c")
    assert drain(reg) == [("index", "s/a")]
    if change == "deleted":
        reg.delete_document("s/a")
    elif change == "edited":
        put(reg, "s/a", content_hash="h2")
    else:
        put(reg, "s/a", groups=("hr",))
    assert reg.canonical_of("s/b") is None
    assert reg.canonical_of("s/c") == "s/b"
    assert ("index", "s/b") in drain(reg)


def test_an_indexed_document_that_becomes_a_copy_is_removed_from_the_index(reg):
    put(reg, "s/a")
    put(reg, "s/b", content_hash="h2")
    drain(reg)
    put(reg, "s/b", content_hash="h1")
    assert reg.canonical_of("s/b") == "s/a"
    assert drain(reg) == [("delete", "s/b")]
    assert reg.indexed_chunk_count() == 2


def test_an_edited_copy_gets_its_own_chunks(reg):
    put(reg, "s/a")
    put(reg, "s/b")
    drain(reg)
    assert put(reg, "s/b", content_hash="h2") == "content"
    assert reg.canonical_of("s/b") is None
    assert drain(reg) == [("index", "s/b")]
