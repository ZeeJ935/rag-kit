"""Document registry and job queue in SQLite.

A document row holds what the source looks like now. The `indexed_hash` column and the `versions`
table hold what the index contains, and change only when a job completes, so a caller must complete
a job only after the index has confirmed the write.

Claiming a job leases it. If the worker dies, the lease expires and the same row is handed out again.
The attempt number guards the row: a worker that lost its lease cannot complete or fail it.

Only index jobs can go dead. Deletes and access changes retry for ever, with a growing wait, because
giving up would leave text searchable by people who must not see it. For a pending job, `lease_until`
is the earliest time it may be claimed.

Documents with the same tenant, content and access groups are duplicates. One is indexed and the rest
are aliases that point to it in `canonical_doc_id`. Copies with different access groups are indexed
separately, so nobody is ever shown the name of a document they may not see.
"""

import sqlite3
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    source TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    indexed_hash TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    canonical_doc_id TEXT REFERENCES documents,
    deleted_at REAL,
    updated_at REAL NOT NULL
);
CREATE INDEX documents_hash ON documents (content_hash);
CREATE TABLE acl (
    doc_id TEXT NOT NULL REFERENCES documents,
    group_name TEXT NOT NULL,
    PRIMARY KEY (doc_id, group_name)
);
CREATE TABLE versions (
    doc_id TEXT NOT NULL REFERENCES documents,
    version INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    chunking_version INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    indexed_at REAL NOT NULL,
    PRIMARY KEY (doc_id, version)
);
CREATE TABLE jobs (
    job_id INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents,
    kind TEXT NOT NULL CHECK (kind IN ('delete', 'acl', 'index')),
    content_hash TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('pending', 'running', 'done', 'dead', 'cancelled')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_until REAL,
    error TEXT,
    updated_at REAL NOT NULL
);
CREATE UNIQUE INDEX jobs_one_pending ON jobs (doc_id, kind) WHERE state = 'pending';
CREATE INDEX jobs_state ON jobs (state, doc_id);
"""


@dataclass(frozen=True)
class Job:
    job_id: int
    doc_id: str
    kind: str
    content_hash: str
    attempts: int


def doc_id_from_path(source: str, root: Path, path: Path) -> str:
    """Id from the path below the source root, the same on every operating system."""
    relative = path.relative_to(root).as_posix()
    return unicodedata.normalize("NFC", f"{source}/{relative}")


class Registry:
    def __init__(self, path: Path | str, clock: Callable[[], float] = time.time):
        self._clock = clock
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA foreign_keys = ON")
        with self._write():
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in SCHEMA.split(";"):
                    if statement.strip():
                        self._db.execute(statement)
                self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif version != SCHEMA_VERSION:
                raise RuntimeError(f"Registry schema is version {version}, expected {SCHEMA_VERSION}")

    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def _write(self) -> Iterator[None]:
        """One transaction that takes the write lock at the start, so two workers cannot claim one job."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def _document(self, doc_id: str) -> sqlite3.Row | None:
        return self._db.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()

    def document(self, doc_id: str) -> dict | None:
        row = self._document(doc_id)
        return dict(row) if row else None

    def acl_groups(self, doc_id: str) -> list[str]:
        rows = self._db.execute("SELECT group_name FROM acl WHERE doc_id = ? ORDER BY group_name", (doc_id,))
        return [row[0] for row in rows]

    def upsert_document(
        self, doc_id: str, *, tenant: str, source: str, content_hash: str, acl_groups: Iterable[str]
    ) -> str:
        """Record what the source holds now and queue the work. Returns new, content, acl or unchanged."""
        groups = sorted(set(acl_groups))
        with self._write():
            row = self._document(doc_id)
            if row and (row["tenant"], row["source"]) != (tenant, source):
                raise ValueError(f"{doc_id} already belongs to another tenant or source")
            revived = row is not None and row["deleted_at"] is not None
            if row is None or revived:
                change = "new"
            elif row["content_hash"] != content_hash:
                change = "content"
            elif self.acl_groups(doc_id) != groups:
                change = "acl"
            else:
                change = "unchanged"
            acl_changed = row is not None and self.acl_groups(doc_id) != groups
            was_alias = row is not None and row["canonical_doc_id"] is not None

            self._db.execute(
                "INSERT INTO documents (doc_id, tenant, source, content_hash, updated_at)"
                " VALUES (?, ?, ?, ?, ?) ON CONFLICT (doc_id) DO UPDATE SET"
                " content_hash = excluded.content_hash, updated_at = excluded.updated_at, deleted_at = NULL",
                (doc_id, tenant, source, content_hash, self._clock()),
            )
            self._db.execute("DELETE FROM acl WHERE doc_id = ?", (doc_id,))
            self._db.executemany("INSERT INTO acl VALUES (?, ?)", [(doc_id, g) for g in groups])
            if revived:
                self._cancel(doc_id, "delete")
                self._db.execute("UPDATE documents SET indexed_hash = NULL WHERE doc_id = ?", (doc_id,))

            if change in ("new", "content"):
                self._enqueue(doc_id, "index", content_hash)
            # Chunks already in the index must get new access rules without waiting for re-embedding.
            if acl_changed and row["chunk_count"]:
                self._enqueue(doc_id, "acl", content_hash)
            elif acl_changed:
                self._enqueue(doc_id, "index", content_hash)

            if change != "unchanged":
                # It may no longer match its group. It rejoins one below if it still does.
                self._db.execute("UPDATE documents SET canonical_doc_id = NULL WHERE doc_id = ?", (doc_id,))
                if was_alias:
                    self._enqueue(doc_id, "index", content_hash)
                if row is not None and row["content_hash"] != content_hash:
                    self._regroup(tenant, row["content_hash"])
                self._regroup(tenant, content_hash)
        return change

    def _regroup(self, tenant: str, content_hash: str) -> None:
        """Give each set of duplicates one original, and queue the work that follows from changes."""
        rows = self._db.execute(
            "SELECT * FROM documents WHERE tenant = ? AND content_hash = ? AND deleted_at IS NULL"
            " ORDER BY doc_id",
            (tenant, content_hash),
        ).fetchall()
        groups: dict[tuple, list[sqlite3.Row]] = {}
        for row in rows:
            groups.setdefault(tuple(self.acl_groups(row["doc_id"])), []).append(row)
        for members in groups.values():
            # Keep the original that is already indexed, so a new copy does not move it.
            original = min(
                members,
                key=lambda r: (r["canonical_doc_id"] is not None, r["indexed_hash"] != content_hash),
            )["doc_id"]
            for row in members:
                doc_id, previous = row["doc_id"], row["canonical_doc_id"]
                target = None if doc_id == original else original
                if target == previous:
                    continue
                self._db.execute(
                    "UPDATE documents SET canonical_doc_id = ? WHERE doc_id = ?", (target, doc_id)
                )
                if target is None:
                    self._cancel(doc_id, "delete")
                    self._enqueue(doc_id, "index", content_hash)
                elif previous is None:
                    self._cancel(doc_id, "index")
                    self._cancel(doc_id, "acl")
                    running = self._db.execute(
                        "SELECT 1 FROM jobs WHERE doc_id = ? AND state = 'running'", (doc_id,)
                    ).fetchone()
                    if row["chunk_count"] or running:
                        self._enqueue(doc_id, "delete", content_hash)

    def live_documents(self) -> dict[str, str]:
        """Every document that has not been deleted, with its source."""
        rows = self._db.execute("SELECT doc_id, source FROM documents WHERE deleted_at IS NULL")
        return dict(rows.fetchall())

    def has_restricted_documents(self) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM acl JOIN documents USING (doc_id)"
            " WHERE deleted_at IS NULL AND group_name != 'all' LIMIT 1"
        ).fetchone()
        return row is not None

    def has_open_job(self, doc_id: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM jobs WHERE doc_id = ? AND state IN ('pending', 'running') LIMIT 1", (doc_id,)
        ).fetchone()
        return row is not None

    def requeue(self, doc_id: str) -> None:
        """Index a document again because the index does not hold what it should."""
        with self._write():
            self._enqueue(doc_id, "index", self._document(doc_id)["content_hash"])

    def canonical_of(self, doc_id: str) -> str | None:
        """The document whose chunks stand in for this one, or None if it has its own."""
        row = self._document(doc_id)
        return row["canonical_doc_id"] if row else None

    def delete_document(self, doc_id: str) -> None:
        with self._write():
            row = self._document(doc_id)
            if row is None or row["deleted_at"] is not None:
                return
            now = self._clock()
            self._db.execute(
                "UPDATE documents SET deleted_at = ?, updated_at = ? WHERE doc_id = ?", (now, now, doc_id)
            )
            self._cancel(doc_id, "index")
            self._cancel(doc_id, "acl")
            self._enqueue(doc_id, "delete", row["content_hash"])
            self._db.execute("UPDATE documents SET canonical_doc_id = NULL WHERE doc_id = ?", (doc_id,))
            self._regroup(row["tenant"], row["content_hash"])

    def _enqueue(self, doc_id: str, kind: str, content_hash: str) -> None:
        self._db.execute(
            "INSERT INTO jobs (doc_id, kind, content_hash, state, updated_at)"
            " VALUES (?, ?, ?, 'pending', ?) ON CONFLICT (doc_id, kind) WHERE state = 'pending'"
            " DO UPDATE SET content_hash = excluded.content_hash, updated_at = excluded.updated_at,"
            " lease_until = NULL",
            (doc_id, kind, content_hash, self._clock()),
        )

    def _cancel(self, doc_id: str, kind: str) -> None:
        self._db.execute(
            "UPDATE jobs SET state = 'cancelled' WHERE doc_id = ? AND kind = ? AND state = 'pending'",
            (doc_id, kind),
        )

    def claim(self, lease_seconds: float = 600, max_attempts: int = 3) -> Job | None:
        """Lease the next job: deletes first, then access changes, then indexing."""
        with self._write():
            now = self._clock()
            # A deleted document or an alias has nothing to index, whether its job is waiting or abandoned.
            self._db.execute(
                "UPDATE jobs SET state = 'cancelled', updated_at = :now WHERE kind != 'delete'"
                " AND (state = 'pending' OR (state = 'running' AND lease_until < :now))"
                " AND doc_id IN (SELECT doc_id FROM documents WHERE deleted_at IS NOT NULL"
                " OR canonical_doc_id IS NOT NULL)",
                {"now": now},
            )
            self._db.execute(
                "UPDATE jobs SET state = 'dead', error = 'worker lost too many times', updated_at = ?"
                " WHERE state = 'running' AND kind = 'index' AND lease_until < ? AND attempts >= ?",
                (now, now, max_attempts),
            )
            row = self._db.execute(
                "SELECT * FROM jobs AS j WHERE (state = 'running' AND lease_until < :now)"
                " OR (state = 'pending' AND COALESCE(lease_until, 0) <= :now AND NOT EXISTS"
                "     (SELECT 1 FROM jobs AS r WHERE r.doc_id = j.doc_id AND r.state = 'running'))"
                " ORDER BY CASE kind WHEN 'delete' THEN 0 WHEN 'acl' THEN 1 ELSE 2 END, job_id LIMIT 1",
                {"now": now},
            ).fetchone()
            if row is None:
                return None
            self._db.execute(
                "UPDATE jobs SET state = 'running', attempts = attempts + 1, lease_until = ?,"
                " updated_at = ? WHERE job_id = ?",
                (now + lease_seconds, now, row["job_id"]),
            )
        return Job(row["job_id"], row["doc_id"], row["kind"], row["content_hash"], row["attempts"] + 1)

    def _finish(self, job: Job, state: str, error: str | None = None) -> None:
        changed = self._db.execute(
            "UPDATE jobs SET state = ?, error = ?, lease_until = NULL, updated_at = ?"
            " WHERE job_id = ? AND state = 'running' AND attempts = ?",
            (state, error, self._clock(), job.job_id, job.attempts),
        ).rowcount
        if not changed:
            raise RuntimeError(f"Job {job.job_id} is no longer held by this worker")

    def complete(
        self,
        job: Job,
        *,
        chunk_count: int | None = None,
        chunking_version: int | None = None,
        embedding_model: str | None = None,
    ) -> None:
        """Mark a job done and record what the index now holds. Index jobs need all three values."""
        with self._write():
            self._finish(job, "done")
            if job.kind == "index":
                if None in (chunk_count, chunking_version, embedding_model):
                    raise ValueError("An index job needs chunk_count, chunking_version and embedding_model")
                self._db.execute(
                    "UPDATE documents SET indexed_hash = ?, chunk_count = ? WHERE doc_id = ?",
                    (job.content_hash, chunk_count, job.doc_id),
                )
                self._db.execute(
                    "INSERT INTO versions SELECT ?, COALESCE(MAX(version), 0) + 1, ?, ?, ?, ?, ?"
                    " FROM versions WHERE doc_id = ?",
                    (
                        job.doc_id,
                        job.content_hash,
                        chunk_count,
                        chunking_version,
                        embedding_model,
                        self._clock(),
                        job.doc_id,
                    ),
                )
            elif job.kind == "delete":
                self._db.execute(
                    "UPDATE documents SET indexed_hash = NULL, chunk_count = 0 WHERE doc_id = ?",
                    (job.doc_id,),
                )

    def release(self, job: Job, retry_after: float = 0) -> None:
        """Hand back a job that was not attempted to the end. It does not count as an attempt."""
        with self._write():
            newer = self._db.execute(
                "SELECT 1 FROM jobs WHERE doc_id = ? AND kind = ? AND state = 'pending'",
                (job.doc_id, job.kind),
            ).fetchone()
            self._finish(job, "cancelled" if newer else "pending")
            wait = self._clock() + retry_after if retry_after else None
            self._db.execute(
                "UPDATE jobs SET attempts = attempts - 1, lease_until = ?"
                " WHERE job_id = ? AND state = 'pending'",
                (wait, job.job_id),
            )

    def fail(self, job: Job, error: str, max_attempts: int = 3, retry_after: float = 0) -> None:
        """Queue the job again. An index job is left dead after its last attempt."""
        with self._write():
            if job.kind == "index" and job.attempts >= max_attempts:
                self._finish(job, "dead", error)
                return
            newer = self._db.execute(
                "SELECT 1 FROM jobs WHERE doc_id = ? AND kind = ? AND state = 'pending'",
                (job.doc_id, job.kind),
            ).fetchone()
            # A newer job for the same work replaces this one.
            self._finish(job, "cancelled" if newer else "pending", error)
            if not newer:
                wait = retry_after if job.kind == "index" else min(30 * 2 ** min(job.attempts, 10), 3600)
                self._db.execute(
                    "UPDATE jobs SET lease_until = ? WHERE job_id = ?", (self._clock() + wait, job.job_id)
                )

    def has_work(self) -> bool:
        now = self._clock()
        return (
            self._db.execute(
                "SELECT 1 FROM jobs WHERE (state = 'running' AND lease_until < ?)"
                " OR (state = 'pending' AND COALESCE(lease_until, 0) <= ?) LIMIT 1",
                (now, now),
            ).fetchone()
            is not None
        )

    def reclaim(self) -> None:
        """Expire every lease. Only for a caller that knows no other worker is alive."""
        with self._write():
            self._db.execute("UPDATE jobs SET lease_until = 0 WHERE state = 'running'")

    def dead_jobs(self) -> list[dict]:
        """Index jobs that gave up and still matter: the index lacks what the source holds."""
        rows = self._db.execute(
            "SELECT j.job_id, j.doc_id, j.error FROM jobs AS j JOIN documents AS d USING (doc_id)"
            " WHERE j.state = 'dead' AND d.deleted_at IS NULL AND d.canonical_doc_id IS NULL"
            " AND d.content_hash = j.content_hash AND d.indexed_hash IS NOT j.content_hash"
            " AND NOT EXISTS (SELECT 1 FROM jobs AS n WHERE n.doc_id = j.doc_id AND n.job_id > j.job_id)"
            " ORDER BY j.job_id"
        )
        return [dict(row) for row in rows]

    def retry_dead(self) -> int:
        with self._write():
            jobs = self.dead_jobs()
            self._db.executemany(
                "UPDATE jobs SET state = 'pending', attempts = 0, error = NULL, lease_until = NULL,"
                " updated_at = ? WHERE job_id = ?",
                [(self._clock(), job["job_id"]) for job in jobs],
            )
        return len(jobs)

    def job_counts(self) -> dict[str, int]:
        return dict(self._db.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall())

    def indexed_chunk_count(self) -> int:
        return self._db.execute("SELECT COALESCE(SUM(chunk_count), 0) FROM documents").fetchone()[0]

    def versions(self, doc_id: str) -> list[dict]:
        rows = self._db.execute("SELECT * FROM versions WHERE doc_id = ? ORDER BY version", (doc_id,))
        return [dict(row) for row in rows]
