"""Keeping the index in step with the source files: sync, reconciliation and access changes."""

import pytest
from qdrant_client import models
from test_upsert import pipe  # noqa: F401

from rag.access import Access, load_access, rules_for
from rag.ingest.chunk import Chunker
from rag.ingest.extract import Block, NoText, ParsedDocument
from rag.ingest.reconcile import TooMany, reconcile
from rag.ingest.sync import TooManyRemoved, sync
from rag.ingest.upsert import of_document as of
from rag.query.search import MODES, Searcher

pytestmark = pytest.mark.slow


class Extractor:
    def extract(self, path, *, doc_id, source):
        text = path.read_text(encoding="utf-8")
        if "CORRUPT" in text:
            raise ValueError("cannot be read")
        blocks = [Block("text", 0, p, None, None) for p in text.split("\n\n") if p.strip()]
        if not blocks:
            raise NoText("no text found")
        return ParsedDocument(doc_id, source, path.stem, 0, blocks)


class Source:
    """A source folder under the pipeline's temporary data folder."""

    def __init__(self, pipe):  # noqa: F811
        self.pipe, self.data = pipe, pipe.dirs["parsed"].parent
        self.folder = self.data / "raw" / "s"
        self.folder.mkdir(parents=True)
        self.access = Access()

    def write(self, name, *paragraphs):
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n\n".join(paragraphs), encoding="utf-8")

    def sync(self, **options):
        chunker = Chunker(lambda t: len(t.split()), target=10, maximum=20, version=1)
        report = sync(self.data, self.pipe.registry, Extractor(), chunker, self.access, **options)
        if not options.get("dry_run"):
            self.pipe.run()
        return report

    def texts(self, doc_id):
        return sorted(p.payload["text"] for p in self.pipe.points(doc_id=doc_id))


@pytest.fixture
def source(pipe):  # noqa: F811
    return Source(pipe)


def paragraphs(word, n=5):
    return [" ".join(f"{word}{i}" for _ in range(8)) for i in range(n)]


def test_new_changed_shrunk_and_unchanged_files(source):
    source.write("a.md", *paragraphs("alpha"))
    source.write("b.md", "Bravo stays.")
    first = source.sync()
    assert sorted(first.added) == ["s/a.md", "s/b.md"]
    long_count = len(source.texts("s/a.md"))
    assert long_count > 1

    nothing = source.sync()
    assert (nothing.added, nothing.changed, nothing.removed) == ([], [], [])
    assert source.pipe.registry.job_counts() == {"done": 2}

    source.write("a.md", "Alpha is short now.")
    again = source.sync()
    assert again.changed == ["s/a.md"]
    assert source.texts("s/a.md") == ["Alpha is short now."]


def test_a_deleted_file_leaves_nothing_behind_and_can_come_back(source):
    source.write("a.md", "Alpha.")
    source.write("b.md", "Bravo.")
    source.sync()
    (source.folder / "a.md").unlink()
    assert source.sync().removed == ["s/a.md"]
    assert source.texts("s/a.md") == [] and source.texts("s/b.md") == ["Bravo."]
    assert source.sync().removed == []
    source.write("a.md", "Alpha.")
    source.sync()
    assert source.texts("s/a.md") == ["Alpha."]


@pytest.mark.parametrize("empty", ["", "<!-- only a comment -->"])
def test_an_emptied_file_is_removed_but_a_corrupt_one_keeps_its_old_text(source, empty):
    source.write("a.md", "Alpha.")
    source.write("b.md", "Bravo.")
    source.sync()
    source.write("a.md", empty)
    source.write("b.md", "CORRUPT")
    report = source.sync()
    assert source.texts("s/a.md") == []
    assert source.texts("s/b.md") == ["Bravo."] and "s/b.md" in report.failed


def test_a_dry_run_changes_nothing(source):
    source.write("a.md", "Alpha.")
    source.sync()
    (source.folder / "a.md").unlink()
    source.write("b.md", "Bravo.")
    report = source.sync(dry_run=True)
    assert (report.added, report.removed) == (["s/b.md"], ["s/a.md"])
    assert source.pipe.registry.document("s/a.md")["deleted_at"] is None


def test_losing_many_files_at_once_is_refused(source):
    for n in range(12):
        source.write(f"{n}.md", f"Text {n}.")
    source.sync()
    for n in range(11):
        (source.folder / f"{n}.md").unlink()
    with pytest.raises(TooManyRemoved):
        source.sync()
    assert source.pipe.client.count(source.pipe.collection, exact=True).count == 12
    assert len(source.sync(allow_mass_delete=True).removed) == 11


def test_a_missing_source_folder_is_refused(source):
    source.write("a.md", "Alpha.")
    source.sync()
    source.folder.rename(source.folder.with_name("moved"))
    with pytest.raises(TooManyRemoved, match="folder"):
        source.sync()


def search(source, mode, *groups):
    class Embedder:
        name = source.pipe.embedder.name

        def embed_query(self, text):
            return source.pipe.embedder.embed_documents([text])[0]

    searcher = Searcher(source.pipe.client, Embedder(), alias=source.pipe.alias)
    hits = searcher.search("expenses", tenant="default", groups=list(groups), mode=mode)
    return {h.doc_id for h in hits}


def test_revoked_access_takes_effect_after_sync_in_every_search_mode(source):
    source.write("open/a.md", "Expenses are reimbursed.")
    source.write("pay/b.md", "Expenses of directors.")
    source.access = Access({"s": {"pay/": ["hr"]}})
    source.sync()
    for mode in MODES:
        assert search(source, mode, "all") == {"s/open/a.md"}
        assert search(source, mode, "all", "hr") == {"s/open/a.md", "s/pay/b.md"}

    source.access = Access({"s": {"pay/": ["finance"]}})
    source.sync()
    for mode in MODES:
        assert search(source, mode, "hr") == set()
        assert search(source, mode, "finance") == {"s/pay/b.md"}


def test_the_longest_rule_wins_and_a_lost_rules_file_is_refused(tmp_path, source):
    rules = tmp_path / "access.toml"
    rules.write_text('[s]\n"pay/" = ["hr"]\n"pay/public/" = ["all"]\n"typo/" = ["x"]\n', encoding="utf-8")
    access = load_access(rules)
    assert access.groups_for("s/pay/a.md") == ["hr"]
    assert access.groups_for("s/pay/public/a.md") == ["all"]
    assert access.groups_for("other/a.md") == ["all"]
    assert access.unused(["s/pay/a.md", "s/pay/public/a.md"]) == ["s: typo/"]
    rules.write_text('[s]\n"pay/" = "hr"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="list of group names"):
        load_access(rules)

    source.access = Access({"s": {"a": ["hr"]}})
    source.write("a.md", "Alpha.")
    source.sync()
    with pytest.raises(RuntimeError, match="are restricted"):
        rules_for(tmp_path / "missing.toml", source.pipe.registry)


def plant(source, doc_id, chunk_index, groups=("all",)):
    point = models.PointStruct(
        id=f"00000000-0000-0000-0000-{chunk_index:012d}",
        vector={"dense": [1.0, 1.0, 1.0, 1.0]},
        payload={
            "doc_id": doc_id,
            "chunk_index": chunk_index,
            "tenant": "default",
            "acl_groups": list(groups),
            "content_hash": "x",
            "text": "planted",
        },  # fmt: skip
    )
    source.pipe.client.upsert(source.pipe.collection, [point], wait=True)


def test_reconciliation_removes_orphans_repairs_access_and_requeues_missing_chunks(source):
    source.write("a.md", "Alpha.")
    source.write("b.md", "Bravo.")
    source.write("c.md", "Charlie.")
    source.sync()
    pipe = source.pipe  # noqa: F811
    plant(source, "s/ghost.md", 1)  # no such document
    plant(source, "s/a.md", 7)  # past the end of a document
    pipe.client.set_payload(pipe.collection, {"acl_groups": ["everyone"]}, points=of("s/b.md"), wait=True)
    pipe.client.delete(pipe.collection, models.FilterSelector(filter=of("s/c.md")), wait=True)

    dry = reconcile(pipe.registry, pipe.client, pipe.collection, dry_run=True)
    assert dry.orphans == {"s/a.md": 1, "s/ghost.md": 1}
    assert pipe.client.count(pipe.collection, exact=True).count == 4

    report = reconcile(pipe.registry, pipe.client, pipe.collection)
    assert (report.orphans, report.access, report.requeued) == (dry.orphans, ["s/b.md"], ["s/c.md"])
    assert pipe.points(doc_id="s/b.md")[0].payload["acl_groups"] == ["all"]
    pipe.run()
    assert pipe.client.count(pipe.collection, exact=True).count == pipe.registry.indexed_chunk_count() == 3
    clean = reconcile(pipe.registry, pipe.client, pipe.collection)
    assert (clean.orphans, clean.access, clean.requeued) == ({}, [], [])


def test_reconciliation_will_not_empty_an_index_because_the_registry_is_lost(source):
    for n in range(150):
        plant(source, f"s/{n}.md", n)
    with pytest.raises(TooMany):
        reconcile(source.pipe.registry, source.pipe.client, source.pipe.collection)
    assert source.pipe.client.count(source.pipe.collection, exact=True).count == 150


def test_chunks_that_are_not_ready_are_waited_for_not_failed(source):
    source.write("a.md", "Alpha.")
    source.sync()
    registry = source.pipe.registry
    registry.upsert_document("s/a.md", tenant="default", source="s", content_hash="newer", acl_groups=["all"])
    for _ in range(4):
        report = source.pipe.run()
    assert report.failed == {} and registry.job_counts() == {"done": 1, "pending": 1}
