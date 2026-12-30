"""Compare the index with the registry and the source folders, and repair the index.

Run:  uv run python -m rag.ingest.reconcile --dry-run   report only
      uv run python -m rag.ingest.reconcile             repair

Meant to run nightly. Chunks that should not exist are removed, wrong access groups are put right and
missing chunks are queued for indexing. Documents with work still queued are left to the worker.
"""

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass, field

from qdrant_client import QdrantClient, models

from rag import config
from rag.ingest.sync import find_files
from rag.ingest.upsert import ALIAS
from rag.registry import Registry

# More orphans than this, and than this share of the index, suggests the registry is the broken side.
MAX_ORPHANS = 100
MAX_ORPHAN_SHARE = 0.2


class TooMany(RuntimeError):
    pass


@dataclass
class Report:
    orphans: dict[str, int] = field(default_factory=dict)  # doc_id to chunks that should not be there
    access: list[str] = field(default_factory=list)
    requeued: list[str] = field(default_factory=list)


def index_contents(client: QdrantClient, collection: str) -> dict[str, list]:
    found, offset = defaultdict(list), None
    fields = ["doc_id", "chunk_index", "acl_groups", "tenant", "content_hash"]
    while True:
        points, offset = client.scroll(
            collection, limit=2000, offset=offset, with_payload=fields, with_vectors=False
        )
        for point in points:
            found[point.payload["doc_id"]].append(point)
        if offset is None:
            return found


def reconcile(
    registry: Registry,
    client: QdrantClient,
    collection: str,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> Report:
    # The index is read first. The registry read afterwards can only be newer, and anything that
    # changed in between has an open job and is left alone.
    found = index_contents(client, collection)
    report, orphan_ids, access = Report(), [], {}
    for doc_id in sorted(set(found) | set(registry.live_documents())):
        if registry.has_open_job(doc_id):
            continue
        document, points = registry.document(doc_id), found.get(doc_id, [])
        if document is None or document["deleted_at"] is not None or document["canonical_doc_id"]:
            kept, extra = [], points
        else:
            count = document["chunk_count"]
            kept = [p for p in points if p.payload["chunk_index"] < count]
            extra = [p for p in points if p.payload["chunk_index"] >= count]
            expected = (document["tenant"], document["indexed_hash"])
            if len(kept) < count or any(
                (p.payload["tenant"], p.payload["content_hash"]) != expected for p in kept
            ):
                report.requeued.append(doc_id)
            groups = registry.acl_groups(doc_id)
            if any(sorted(p.payload["acl_groups"]) != groups for p in kept):
                report.access.append(doc_id)
                access[doc_id] = ([p.id for p in kept], groups)
        if extra:
            report.orphans[doc_id] = len(extra)
            orphan_ids += [p.id for p in extra]

    total = sum(len(points) for points in found.values())
    if not force and len(orphan_ids) > max(MAX_ORPHANS, MAX_ORPHAN_SHARE * total):
        raise TooMany(
            f"{len(orphan_ids)} of {total} chunks are unknown to the registry. Check data/registry.db; "
            "if it is right, run again with --force."
        )
    if dry_run:
        return report
    # Access first: it is what limits who can read.
    for ids, groups in access.values():
        client.set_payload(collection, {"acl_groups": groups}, points=ids, wait=True)
    if orphan_ids:
        client.delete(collection, models.PointIdsList(points=orphan_ids), wait=True)
    for doc_id in report.requeued:
        registry.requeue(doc_id)
    return report


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--dry-run", action="store_true", help="report only")
    args.add_argument("--force", action="store_true", help="remove orphans even when there are very many")
    options = args.parse_args()
    data = config.ROOT / "data"
    client = QdrantClient(config.service_url("QDRANT_URL", 6333), timeout=120)
    with Registry(data / "registry.db") as registry:
        try:
            report = reconcile(registry, client, ALIAS, dry_run=options.dry_run, force=options.force)
        except TooMany as error:
            sys.exit(str(error))
        files = {d for found in find_files(data / "raw").values() for d in found}
        live = set(registry.live_documents())
    verb = "would remove" if options.dry_run else "removed"
    print(f"{verb} {sum(report.orphans.values())} orphan chunks, {len(report.access)} access repairs, "
          f"{len(report.requeued)} documents to index again")  # fmt: skip
    for doc_id, count in report.orphans.items():
        print(f"  orphan {ascii(doc_id)}: {count}")
    for label, ids in (("access", report.access), ("index", report.requeued)):
        for doc_id in ids:
            print(f"  {label} {ascii(doc_id)}")
    if files != live:
        print(f"Sources differ from the registry: {len(files - live)} files not registered, "
              f"{len(live - files)} registered without a file. Run rag.ingest.sync.")  # fmt: skip


if __name__ == "__main__":
    main()
