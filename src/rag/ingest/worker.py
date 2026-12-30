"""Keep the index in step with the registry's job queue until stopped.

Run:  uv run python -m rag.ingest.worker               wait for jobs and work through them
      uv run python -m rag.ingest.worker --once        work through what is waiting, then exit
      uv run python -m rag.ingest.worker --dead        list jobs that gave up
      uv run python -m rag.ingest.worker --retry-dead  queue them again

Killing it at any point is safe: the queue is on disk, and the next start takes over unfinished jobs.
"""

import argparse
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from rag import config
from rag.ingest.upsert import Report, collection_name, ensure_collection, run_jobs, unload_llm
from rag.providers.embedder import LazyEmbedder
from rag.registry import Registry

POLL_SECONDS = 30
MAX_BACKOFF_SECONDS = 300


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def single_worker(path: Path) -> Iterator[None]:
    """Hold a lock for as long as this process lives. The system frees it if the process is killed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = sqlite3.connect(path, timeout=0, isolation_level=None)
    try:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            raise AlreadyRunning("Another worker is already running") from error
        yield
    finally:
        lock.close()


def log(message: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {ascii(message)[1:-1]}", flush=True)


def run(
    registry: Registry,
    drain: Callable[[], Report],
    *,
    release: Callable[[], None] = lambda: None,
    sleep: Callable[[float], None] = time.sleep,
    stop: Callable[[], bool] = lambda: False,
    poll: float = POLL_SECONDS,
) -> None:
    """Drain the queue whenever it holds work. An unreachable index is waited out, not counted."""
    wait = poll
    while not stop():
        if not registry.has_work():
            release()
            sleep(poll)
            continue
        try:
            report = drain()
        except ResponseHandlingException as error:
            log(f"Qdrant is unreachable, trying again in {wait:g} s: {error}")
            sleep(wait)
            wait = min(wait * 2, MAX_BACKOFF_SECONDS)
            continue
        wait = poll
        log(f"{len(report.indexed)} indexed, {len(report.deleted)} deleted, "
            f"{len(report.access)} access updates, {len(report.failed)} failed")  # fmt: skip
        for doc_id, error in report.failed.items():
            log(f"  {doc_id}: {error}")


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = args.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="exit when nothing is waiting")
    mode.add_argument("--dead", action="store_true", help="list jobs that gave up")
    mode.add_argument("--retry-dead", action="store_true", help="queue dead jobs again")
    options = args.parse_args()
    with Registry(config.ROOT / "data" / "registry.db") as registry:
        if options.dead:
            for job in registry.dead_jobs():
                print(f"{ascii(job['doc_id'])}: {ascii(job['error'])}")
            print(f"{len(registry.dead_jobs())} dead")
            return
        if options.retry_dead:
            print(f"{registry.retry_dead()} jobs queued again")
            return

        try:
            # With --once, stop as soon as there is nothing left that can be done now.
            work(registry, once=options.once)
        except AlreadyRunning as error:
            sys.exit(str(error))
        except KeyboardInterrupt:
            log("Stopped")


def work(registry: Registry, *, once: bool) -> None:
    """Become the worker for this machine's queue."""
    data = config.ROOT / "data"
    profile, settings = config.profile(), config.models()
    version = settings["chunking"]["version"]
    embedder = LazyEmbedder(
        settings["embedder"]["name"],
        profile["ingest_device"],
        settings["embedder"]["dimensions"],
        before_load=unload_llm if profile["ingest_device"] != "cpu" else lambda: None,
    )
    client = QdrantClient(config.service_url("QDRANT_URL", 6333), timeout=120)
    collection = collection_name(embedder.name, version)

    def drain() -> Report:
        ensure_collection(client, collection, embedder, version)
        return run_jobs(
            registry, client, collection, embedder, data / "clean", data / "chunks",
            chunking_version=version,
        )  # fmt: skip

    with single_worker(data / "worker.lock"):
        registry.reclaim()
        log("Worker started")
        stop = (lambda: not registry.has_work()) if once else (lambda: False)
        run(registry, drain, release=embedder.release, stop=stop)
        log(f"jobs: {registry.job_counts()}")


if __name__ == "__main__":
    main()
