"""Embedding and upserting, through the real pipeline stages with a stand-in embedder."""

import hashlib
import uuid

import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from rag.ingest.chunk import Chunker, chunk_all
from rag.ingest.clean import clean_all
from rag.ingest.extract import Block, ParsedDocument, save_parsed
from rag.ingest.upsert import bm25, ensure_collection, run_jobs
from rag.registry import Registry

URL = "http://127.0.0.1:6333"


class FakeEmbedder:
    dimensions = 4

    def __init__(self, name="fake@1"):
        self.name, self.embedded = name, []

    def embed_documents(self, texts):
        self.embedded += texts
        return [[b + 1.0 for b in hashlib.sha256(t.encode()).digest()[:4]] for t in texts]


class Pipeline:
    def __init__(self, tmp_path, client):
        self.dirs = {n: tmp_path / n for n in ("parsed", "clean", "chunks")}
        self.registry = Registry(tmp_path / "r.db")
        self.client, self.embedder = client, FakeEmbedder()
        self.collection = f"test_{uuid.uuid4().hex}"
        self.alias = f"{self.collection}_alias"
        self.stamps = 0

    def put(self, name, *paragraphs, title=None):
        self.stamps += 1
        blocks = [Block("text", 0, p, None, None) for p in paragraphs]
        doc = ParsedDocument(f"s/{name}", "s", title or name, 0, blocks)
        save_parsed(self.dirs["parsed"], doc, f"1:{self.stamps}")
        clean_all(self.dirs["parsed"], self.dirs["clean"], self.registry)
        chunker = Chunker(lambda t: len(t.split()), target=10, maximum=20, version=1)
        chunk_all(self.dirs["clean"], self.dirs["chunks"], chunker)

    def run(self):
        return run_jobs(
            self.registry, self.client, self.collection, self.embedder,
            self.dirs["clean"], self.dirs["chunks"], chunking_version=1,
        )  # fmt: skip

    def points(self, **match):
        must = [models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in match.items()]
        found, _ = self.client.scroll(
            self.collection, scroll_filter=models.Filter(must=must), limit=1000, with_vectors=True
        )
        return found


@pytest.fixture
def pipe(tmp_path):
    client = QdrantClient(URL, timeout=30)
    try:
        client.get_collections()
    except ResponseHandlingException:
        pytest.skip("Qdrant is not running")
    pipeline = Pipeline(tmp_path, client)
    ensure_collection(client, pipeline.collection, pipeline.embedder, 1, alias=pipeline.alias)
    yield pipeline
    client.delete_collection(pipeline.collection)
    pipeline.registry.close()


def long(word, n=6):
    return [" ".join(f"{word}{i}" for _ in range(8)) for i in range(n)]


@pytest.mark.slow
def test_count_matches_payload_is_complete_and_rerun_changes_nothing(pipe):
    pipe.put("a.md", *long("alpha"))
    pipe.put("b.md", "Short one.")
    report = pipe.run()
    assert (sorted(report.indexed), report.failed) == (["s/a.md", "s/b.md"], {})
    count = pipe.client.count(pipe.alias, exact=True).count
    assert count == pipe.registry.indexed_chunk_count() > 2
    payload = pipe.points(doc_id="s/a.md")[0].payload
    for field in ("doc_id", "content_hash", "tenant", "acl_groups", "source", "section_path",
                  "embedding_model", "chunking_version", "text", "chunk_index"):  # fmt: skip
        assert field in payload
    assert set(pipe.points(doc_id="s/b.md")[0].vector) == {"dense", "bm25"}
    embedded = len(pipe.embedder.embedded)
    assert pipe.run().indexed == [] and len(pipe.embedder.embedded) == embedded
    assert pipe.client.count(pipe.collection, exact=True).count == count


@pytest.mark.slow
def test_bm25_finds_by_keyword(pipe):
    pipe.put("a.md", "Travel expenses are reimbursed.")
    pipe.put("b.md", "Holidays need approval.")
    pipe.run()
    hits = pipe.client.query_points(pipe.collection, query=bm25("expense"), using="bm25").points
    assert [h.payload["doc_id"] for h in hits] == ["s/a.md"]


@pytest.mark.slow
def test_shrunk_document_leaves_no_old_chunks(pipe):
    pipe.put("a.md", *long("alpha"))
    pipe.run()
    before = len(pipe.points(doc_id="s/a.md"))
    pipe.put("a.md", "Now tiny.")
    pipe.run()
    after = pipe.points(doc_id="s/a.md")
    assert len(after) == 1 < before
    assert after[0].payload["text"] == "Now tiny."
    assert pipe.registry.indexed_chunk_count() == 1


@pytest.mark.slow
def test_deleted_document_cannot_be_found_by_its_title(pipe):
    pipe.put("a.md", "Some words here.", title="Zebra Handbook")
    pipe.run()
    pipe.registry.delete_document("s/a.md")
    assert pipe.run().deleted == ["s/a.md"]
    assert pipe.client.query_points(pipe.collection, query=bm25("Zebra Handbook"), using="bm25").points == []


@pytest.mark.slow
def test_access_change_updates_payload_without_embedding(pipe):
    pipe.put("a.md", "Secret pay bands.")
    pipe.run()
    embedded = len(pipe.embedder.embedded)
    pipe.registry.upsert_document(
        "s/a.md", tenant="default", source="s",
        content_hash=pipe.registry.document("s/a.md")["content_hash"], acl_groups=["hr"],
    )  # fmt: skip
    assert pipe.run().access == ["s/a.md"]
    assert pipe.points(doc_id="s/a.md")[0].payload["acl_groups"] == ["hr"]
    assert len(pipe.embedder.embedded) == embedded


@pytest.mark.slow
def test_one_bad_document_does_not_stop_the_rest(pipe):
    pipe.put("a.md", "Fine.")
    pipe.put("b.md", "Broken.")
    from rag.ingest.extract import parsed_path

    parsed_path(pipe.dirs["chunks"], "s/a.md").write_bytes(b"not parquet")
    report = pipe.run()
    assert (report.indexed, list(report.failed)) == (["s/b.md"], ["s/a.md"])
    assert pipe.registry.job_counts()["pending"] == 1  # waits for a later run


@pytest.mark.slow
def test_a_different_embedding_model_is_refused(pipe):
    with pytest.raises(RuntimeError, match="embedding_model"):
        ensure_collection(pipe.client, pipe.collection, FakeEmbedder("fake@2"), 1, alias=pipe.alias)


def test_jobs_are_handed_back_when_qdrant_is_unreachable(tmp_path):
    pipeline = Pipeline(tmp_path, QdrantClient("http://127.0.0.1:1", timeout=2, check_compatibility=False))
    pipeline.put("a.md", "Words.")
    with pytest.raises(ResponseHandlingException):
        pipeline.run()
    assert pipeline.registry.job_counts() == {"pending": 1}
    assert pipeline.registry.claim().attempts == 1
    pipeline.registry.close()
