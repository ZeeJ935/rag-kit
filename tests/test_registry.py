"""Registry and job queue."""

import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from rag.registry import Registry, doc_id_from_path


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def reg(tmp_path, clock):
    with Registry(tmp_path / "registry.db", clock=clock) as registry:
        yield registry


def put(reg, doc_id="s/a.md", content_hash="h1", groups=("all",), tenant="default"):
    return reg.upsert_document(
        doc_id, tenant=tenant, source="s", content_hash=content_hash, acl_groups=groups
    )


def index(reg, job, chunks=3):
    reg.complete(job, chunk_count=chunks, chunking_version=1, embedding_model="m")


def test_job_of_a_crashed_process_is_picked_up_once(tmp_path, clock):
    db = tmp_path / "registry.db"
    with Registry(db, clock=clock) as reg:
        put(reg)
    crash = (
        "import os, sys\n"
        "from rag.registry import Registry\n"
        "Registry(sys.argv[1], clock=lambda: 1000.0).claim(lease_seconds=60)\n"
        "os._exit(1)\n"
    )
    assert subprocess.run([sys.executable, "-c", crash, str(db)]).returncode == 1
    with Registry(db, clock=clock) as reg:
        assert reg.claim(lease_seconds=60) is None  # the lease still holds
        clock.now += 61
        job = reg.claim(lease_seconds=60)
        assert (job.doc_id, job.kind, job.attempts) == ("s/a.md", "index", 2)
        index(reg, job)
        assert reg.claim(lease_seconds=60) is None
        assert reg.job_counts() == {"done": 1}


def test_running_twice_adds_nothing(reg):
    assert put(reg) == "new"
    assert put(reg) == "unchanged"
    assert reg.job_counts() == {"pending": 1}
    index(reg, reg.claim())
    assert put(reg) == "unchanged"
    assert reg.job_counts() == {"done": 1}
    assert reg.indexed_chunk_count() == 3


def test_late_worker_cannot_finish_a_job_it_lost(reg, clock):
    put(reg)
    slow = reg.claim(lease_seconds=10)
    clock.now += 11
    fresh = reg.claim(lease_seconds=10)
    with pytest.raises(RuntimeError):
        index(reg, slow)
    with pytest.raises(RuntimeError):
        reg.fail(slow, "boom")
    index(reg, fresh)


def test_change_during_a_job_queues_one_more_and_never_runs_both(reg):
    put(reg)
    first = reg.claim()
    put(reg, content_hash="h2")
    put(reg, content_hash="h3")
    assert reg.claim() is None  # one job per document at a time
    index(reg, first)
    second = reg.claim()
    assert second.content_hash == "h3"
    index(reg, second, chunks=1)
    assert reg.claim() is None
    assert reg.indexed_chunk_count() == 1
    assert [v["content_hash"] for v in reg.versions("s/a.md")] == ["h1", "h3"]


def test_failing_job_retries_then_stays_dead(reg):
    put(reg)
    for _ in range(3):
        reg.fail(reg.claim(), "corrupt file", max_attempts=3)
    assert reg.claim() is None
    assert put(reg) == "unchanged"  # the same bytes are not retried
    assert reg.job_counts() == {"dead": 1}
    assert put(reg, content_hash="h2") == "content"
    assert reg.claim().content_hash == "h2"


def test_job_that_keeps_killing_its_worker_goes_dead(reg, clock):
    put(reg)
    for _ in range(3):
        assert reg.claim(lease_seconds=1, max_attempts=3)
        clock.now += 2
    assert reg.claim(lease_seconds=1, max_attempts=3) is None
    assert reg.job_counts() == {"dead": 1}


def test_revoked_access_is_queued_ahead_of_indexing(reg):
    put(reg, groups=("hr", "all"))
    index(reg, reg.claim())
    put(reg, doc_id="s/other.md")
    assert put(reg, groups=("hr",)) == "acl"
    assert reg.acl_groups("s/a.md") == ["hr"]
    assert reg.claim().kind == "acl"


def test_access_change_with_new_content_does_not_wait_for_indexing(reg):
    put(reg)
    index(reg, reg.claim())
    assert put(reg, content_hash="h2", groups=("hr",)) == "content"
    assert [reg.claim().kind, reg.job_counts()["pending"]] == ["acl", 1]


def test_delete_replaces_waiting_work_and_can_be_undone(reg):
    put(reg)
    reg.delete_document("s/a.md")
    reg.delete_document("s/a.md")
    job = reg.claim()
    assert job.kind == "delete"
    assert reg.claim() is None
    reg.complete(job)
    assert reg.indexed_chunk_count() == 0
    assert put(reg) == "new"
    assert reg.claim().kind == "index"


def test_a_doc_id_cannot_move_between_tenants(reg):
    put(reg)
    with pytest.raises(ValueError):
        put(reg, tenant="other")


def test_doc_id_is_the_same_on_both_machines(tmp_path):
    nfd = unicodedata.normalize("NFD", "café.md")
    doc_id = doc_id_from_path("handbook", tmp_path, tmp_path / "a" / nfd)
    assert doc_id == "handbook/a/" + unicodedata.normalize("NFC", "café.md")
    with pytest.raises(ValueError):
        doc_id_from_path("handbook", tmp_path, Path(tmp_path.anchor) / "elsewhere.md")


@pytest.mark.parametrize("kind", ["delete", "acl"])
def test_delete_and_access_jobs_never_give_up(reg, clock, kind):
    put(reg, groups=("hr", "all"))
    index(reg, reg.claim())
    if kind == "delete":
        reg.delete_document("s/a.md")
    else:
        put(reg, groups=("hr",))
    for attempt in range(6):
        job = reg.claim(lease_seconds=1)
        assert job.kind == kind
        if attempt % 2:
            reg.fail(job, "index is down")
            assert reg.claim() is None  # waits before retrying, so other work is not starved
        clock.now += 7200
    assert "dead" not in reg.job_counts()


@pytest.mark.parametrize("ending", ["fails", "crashes"])
def test_index_job_of_a_deleted_document_is_not_retried(reg, clock, ending):
    put(reg)
    job = reg.claim(lease_seconds=10)
    reg.delete_document("s/a.md")
    if ending == "fails":
        reg.fail(job, "boom")
    else:
        clock.now += 11
    delete = reg.claim()
    assert delete.kind == "delete"
    reg.complete(delete)
    assert reg.claim() is None


def test_readding_with_less_access_updates_the_old_chunks_first(reg):
    put(reg, groups=("hr", "all"))
    index(reg, reg.claim())
    reg.delete_document("s/a.md")
    put(reg, groups=("hr",))
    assert reg.claim().kind == "acl"
