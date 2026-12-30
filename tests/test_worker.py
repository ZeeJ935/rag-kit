"""The worker loop: killed processes, dead jobs, an unreachable index and a second worker."""

import subprocess
import sys
from pathlib import Path

import pytest
from qdrant_client.http.exceptions import ResponseHandlingException
from test_upsert import long, pipe  # noqa: F401

from rag.ingest.upsert import Report
from rag.ingest.worker import AlreadyRunning, run, single_worker
from rag.providers.embedder import LazyEmbedder
from rag.registry import Registry

CHILD = Path(__file__).with_name("crashing_worker.py")


def add(registry, doc_id, content_hash="h1"):
    registry.upsert_document(doc_id, tenant="t", source="s", content_hash=content_hash, acl_groups=["all"])


@pytest.fixture
def registry(tmp_path):
    with Registry(tmp_path / "r.db", clock=lambda: 1000.0) as reg:
        yield reg


def test_a_restarted_worker_takes_over_at_once(registry):
    add(registry, "s/a")
    first = registry.claim()
    assert registry.claim() is None and not registry.has_work()  # still leased
    registry.reclaim()
    assert registry.has_work()
    again = registry.claim()
    assert (again.job_id, again.attempts) == (first.job_id, 2)


def test_dead_jobs_are_listed_and_can_be_retried(registry):
    add(registry, "s/a")
    for _ in range(3):
        registry.fail(registry.claim(), "ValueError: corrupt")
    assert [(d["doc_id"], d["error"]) for d in registry.dead_jobs()] == [("s/a", "ValueError: corrupt")]
    assert registry.retry_dead() == 1
    assert registry.dead_jobs() == [] and registry.claim().attempts == 1


def test_a_dead_job_for_old_content_is_not_retried(registry):
    add(registry, "s/a")
    for _ in range(3):
        registry.fail(registry.claim(), "x")
    add(registry, "s/a", "h2")
    assert registry.dead_jobs() == [] and registry.retry_dead() == 0


def test_the_loop_waits_when_idle_and_backs_off_while_the_index_is_down(registry):
    add(registry, "s/a")
    waits, outcomes, released = [], ["down", "down", "ok"], []

    def drain():
        if outcomes.pop(0) == "down":
            raise ResponseHandlingException(ConnectionError("refused"))
        job = registry.claim()
        registry.complete(job, chunk_count=1, chunking_version=1, embedding_model="m")
        return Report(indexed=[job.doc_id])

    run(
        registry, drain, release=lambda: released.append(True), sleep=waits.append,
        stop=lambda: len(waits) >= 4, poll=5,
    )  # fmt: skip
    assert waits == [5, 10, 5, 5]  # two failures, doubling; then idle
    assert released and outcomes == []


def test_only_one_worker_at_a_time(tmp_path):
    with single_worker(tmp_path / "lock"):
        with pytest.raises(AlreadyRunning):
            with single_worker(tmp_path / "lock"):
                pass
    with single_worker(tmp_path / "lock"):
        pass


def die(pipe, mode, value="0", ahead=1):  # noqa: F811
    command = [sys.executable, str(CHILD), str(pipe.dirs["clean"].parent), pipe.collection, mode, str(value)]
    done = subprocess.run([*command, str(ahead)], cwd=CHILD.parent, capture_output=True, timeout=120)
    return done.returncode


def assert_complete(pipe, documents):  # noqa: F811
    """Every document indexed once, the index holding exactly what the registry says."""
    pipe.registry.reclaim()
    pipe.run()
    assert pipe.registry.job_counts() == {"done": documents}
    assert pipe.client.count(pipe.collection, exact=True).count == pipe.registry.indexed_chunk_count() > 0
    assert len({p.payload["doc_id"] for p in pipe.points()}) == documents


@pytest.mark.slow
@pytest.mark.parametrize("mode,value", [("call", 1), ("call", 3), ("before-complete", 0)])
def test_killing_the_worker_loses_and_duplicates_nothing(pipe, mode, value):  # noqa: F811
    for name in "abcd":
        pipe.put(f"{name}.md", *long(name))
    assert die(pipe, mode, value) == 9
    assert_complete(pipe, 4)


@pytest.mark.slow
def test_a_document_that_kills_the_worker_goes_dead_and_takes_no_others(pipe):  # noqa: F811
    for name in ("a", "b", "poison", "z"):
        pipe.put(f"{name}.md", *long(name))
    codes = [die(pipe, "text", "poison0", ahead=512) for _ in range(6)]
    assert codes[-1] == 0  # the worker survives once the bad document is set aside
    assert [d["doc_id"] for d in pipe.registry.dead_jobs()] == ["s/poison.md"]
    assert pipe.registry.job_counts() == {"done": 3, "dead": 1}
    assert {p.payload["doc_id"] for p in pipe.points()} == {"s/a.md", "s/b.md", "s/z.md"}


def test_the_model_is_loaded_only_when_something_needs_embedding():
    events = []

    class Model:
        def __init__(self, name, device):
            events.append("load")

        def embed_documents(self, texts):
            return [[1.0] for _ in texts]

    embedder = LazyEmbedder("m", "cuda", 1, revision="abc", before_load=lambda: events.append("unload llm"),
                            load=Model)  # fmt: skip
    assert (embedder.name, embedder.dimensions, events) == ("m@abc", 1, [])
    embedder.embed_documents(["x"])
    embedder.embed_documents(["y"])
    assert events == ["unload llm", "load"]
    embedder.release()
    embedder.embed_documents(["z"])
    assert events == ["unload llm", "load"] * 2
