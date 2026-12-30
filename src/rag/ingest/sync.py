"""Bring the registry and the stage files in step with data/raw/, then process the queue.

Run:  uv run python -m rag.ingest.sync --dry-run   say what would change
      uv run python -m rag.ingest.sync             apply it

Every folder under data/raw/ is a source. New and changed files are extracted, cleaned and chunked.
Deleted and emptied files are removed everywhere. Access rules come from data/access.toml.
"""

import argparse
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

from rag import config
from rag.access import Access, rules_for
from rag.ingest.chunk import Chunker, chunk_all, default_chunker
from rag.ingest.clean import clean_all
from rag.ingest.extract import (
    EXTRACTOR_VERSION,
    SUFFIXES,
    Extractor,
    extract_all,
    parsed_path,
    read_metadata,
)
from rag.ingest.worker import AlreadyRunning, single_worker, work
from rag.registry import Registry, doc_id_from_path

# Losing more than this many documents and this share of a source looks like a broken mount or copy.
MAX_REMOVED = 10
MAX_REMOVED_SHARE = 0.2
STAGES = ("parsed", "clean", "chunks")


class TooManyRemoved(RuntimeError):
    pass


@dataclass
class Report:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    unused_rules: list[str] = field(default_factory=list)


class LazyExtractor:
    """Docling takes a while to load, and most runs have nothing to extract."""

    def __init__(self, device: str):
        self.device, self.loaded = device, None

    def extract(self, path: Path, **ids):
        self.loaded = self.loaded or Extractor(self.device)
        return self.loaded.extract(path, **ids)


def find_files(raw: Path) -> dict[str, dict[str, Path]]:
    """Source name to {doc_id: file}."""
    return {
        root.name: {
            doc_id_from_path(root.name, root, path): path
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.suffix.lower() in SUFFIXES
        }
        for root in sorted(p for p in raw.iterdir() if p.is_dir())
    }


def gone(files: dict[str, dict[str, Path]], registry: Registry, allow: bool) -> list[str]:
    """Registered documents whose file is no longer there."""
    live = registry.live_documents()
    removed = []
    for source in sorted(set(live.values())):
        known = [doc_id for doc_id, s in live.items() if s == source]
        missing = sorted(d for d in known if d not in files.get(source, {}))
        if not allow and source not in files:
            raise TooManyRemoved(f"The folder for {source} is missing; {len(known)} documents would go")
        if not allow and len(missing) > max(MAX_REMOVED, MAX_REMOVED_SHARE * len(known)):
            raise TooManyRemoved(
                f"{len(missing)} of {len(known)} documents in {source} are gone. Check the folder; "
                "if that is right, run again with --allow-mass-delete."
            )
        removed += missing
    return removed


def remove_stages(data: Path, doc_id: str, stages: tuple[str, ...] = STAGES) -> None:
    for stage in stages:
        parsed_path(data / stage, doc_id).unlink(missing_ok=True)


def is_extracted(data: Path, doc_id: str, path: Path) -> bool:
    saved = parsed_path(data / "parsed", doc_id)
    stamp = f"{EXTRACTOR_VERSION}:{hashlib.sha256(path.read_bytes()).hexdigest()}"
    return saved.exists() and read_metadata(saved)["stamp"] == stamp


def sync(
    data: Path,
    registry: Registry,
    extractor,
    chunker: Chunker,
    access: Access,
    *,
    allow_mass_delete: bool = False,
    dry_run: bool = False,
) -> Report:
    raw = data / "raw"
    if not raw.is_dir():
        raise TooManyRemoved(f"The folder {raw} is missing")
    files = find_files(raw)
    present = {doc_id: path for found in files.values() for doc_id, path in found.items()}
    report = Report(removed=gone(files, registry, allow_mass_delete))
    report.unused_rules = access.unused(present)
    live = registry.live_documents()
    stale = [doc_id for doc_id, path in present.items() if not is_extracted(data, doc_id, path)]
    report.added = sorted(d for d in present if d not in live)
    report.changed = sorted(d for d in stale if d in live)
    if dry_run:
        return report

    # Stage files go before the registry entry, so a crash in between is finished by the next run
    # and cleaning cannot bring a deleted document back.
    for path in (data / "parsed").glob("*.parquet"):
        doc_id = read_metadata(path)["doc_id"]
        if doc_id not in present:
            remove_stages(data, doc_id)
    for doc_id in report.removed:
        remove_stages(data, doc_id)
        registry.delete_document(doc_id)

    empty = []
    for source in files:
        extracted = extract_all(source, raw / source, data / "parsed", extractor)
        report.failed |= extracted.failed
        empty += extracted.empty
    for doc_id in empty:
        remove_stages(data, doc_id)
    cleaned = clean_all(data / "parsed", data / "clean", registry, access)
    report.failed |= cleaned.failed
    for doc_id in cleaned.empty:
        remove_stages(data, doc_id, ("clean", "chunks"))
    # A file with nothing in it must not leave its old text searchable.
    for doc_id in empty + cleaned.empty:
        if doc_id in registry.live_documents():
            registry.delete_document(doc_id)
            report.removed.append(doc_id)
    report.added = sorted(d for d in report.added if d in registry.live_documents())
    report.failed |= chunk_all(data / "clean", data / "chunks", chunker).failed
    return report


def show(report: Report) -> None:
    print(
        f"{len(report.added)} new, {len(report.changed)} changed, {len(report.removed)} removed, "
        f"{len(report.failed)} failed"
    )
    for doc_id, error in report.failed.items():
        print(f"  {ascii(doc_id)}: {ascii(error)}")
    for rule in report.unused_rules:
        print(f"WARNING: access rule matches no file: {ascii(rule)}")


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--dry-run", action="store_true", help="say what would change, and change nothing")
    args.add_argument("--allow-mass-delete", action="store_true", help="many files really were deleted")
    args.add_argument("--no-index", action="store_true", help="leave the queued work to a worker")
    options = args.parse_args()
    data = config.ROOT / "data"
    with single_worker(data / "sync.lock"), Registry(data / "registry.db") as registry:
        try:
            report = sync(
                data,
                registry,
                LazyExtractor(config.profile()["ingest_device"]),
                default_chunker(),
                rules_for(data / "access.toml", registry),
                allow_mass_delete=options.allow_mass_delete,
                dry_run=options.dry_run,
            )
        except TooManyRemoved as error:
            sys.exit(str(error))
        show(report)
        if options.dry_run or options.no_index:
            return
        try:
            work(registry, once=True)
        except AlreadyRunning:
            print("A worker is already running and will process the changes.")


if __name__ == "__main__":
    main()
