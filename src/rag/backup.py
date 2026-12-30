"""Back up the registry and the search index, and restore them into an empty place.

Run: uv run python -m rag.backup                      writes data/backups/<time>/
     uv run python -m rag.backup --restore <folder> --into <data folder> --qdrant <url>

A backup holds document text and account hashes. It stays in data/; copy it to another disk to survive
losing this one. Restoring never overwrites a registry or a collection that is already there.
"""

import argparse
import hashlib
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import httpx
from qdrant_client import QdrantClient, models

from rag import config
from rag.ingest.upsert import ALIAS
from rag.ingest.worker import single_worker

# Files beside the documents that cannot be rebuilt from them.
SETTINGS = ("access.toml", "users.toml", "feedback.jsonl")
MANIFEST = "manifest.json"
SNAPSHOT = "index.snapshot"
TIMEOUT = 3600


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def copy_database(source: Path, target: Path) -> None:
    """A consistent copy of a database that may be open elsewhere."""
    if not source.exists():
        raise RuntimeError(f"There is no registry at {source}")
    with sqlite3.connect(source) as old, sqlite3.connect(target) as new:
        old.backup(new)
    old.close()
    new.close()


def back_up(
    folder: Path,
    data: Path,
    client: QdrantClient,
    url: str,
    *,
    alias: str = ALIAS,
    registry: Path | None = None,
) -> Path:
    collection = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}.get(alias)
    if collection is None:
        raise RuntimeError(f"There is no collection behind {alias}")
    folder.mkdir(parents=True)
    # No worker may write between the two copies, or they would disagree.
    with single_worker(data / "worker.lock"):
        copy_database(registry or data / "registry.db", folder / "registry.db")
        points = client.count(collection, exact=True).count
        snapshot = client.create_snapshot(collection, wait=True).name
    try:
        source = f"{url}/collections/{collection}/snapshots/{snapshot}"
        with httpx.stream("GET", source, timeout=TIMEOUT) as response:
            response.raise_for_status()
            with (folder / SNAPSHOT).open("wb") as file:
                for block in response.iter_bytes():
                    file.write(block)
    finally:
        client.delete_snapshot(collection, snapshot, wait=True)
    for name in SETTINGS:
        if (data / name).exists():
            shutil.copyfile(data / name, folder / name)
    manifest = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "collection": collection,
        "alias": alias,
        "points": points,
        "files": {p.name: digest(p) for p in sorted(folder.iterdir())},
    }
    # Written last: a folder without it is an unfinished backup.
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return folder


def restore(
    folder: Path,
    data: Path,
    client: QdrantClient,
    url: str,
    *,
    collection: str | None = None,
    alias: str | None = None,
) -> int:
    """Returns the number of points restored."""
    if not (folder / MANIFEST).exists():
        raise RuntimeError(f"{folder} has no {MANIFEST}; the backup did not finish")
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if not (folder / name).exists() or digest(folder / name) != expected:
            raise RuntimeError(f"{name} in {folder} is missing or damaged")
    collection, alias = collection or manifest["collection"], alias or manifest["alias"]
    files = [name for name in manifest["files"] if name != SNAPSHOT]
    if client.collection_exists(collection):
        raise RuntimeError(f"Collection {collection} is already there")
    if alias in {a.alias_name for a in client.get_aliases().aliases}:
        raise RuntimeError(f"Alias {alias} is already in use")
    for name in files:
        if (data / name).exists():
            raise RuntimeError(f"{data / name} is already there")

    with (folder / SNAPSHOT).open("rb") as file:
        response = httpx.post(
            f"{url}/collections/{collection}/snapshots/upload",
            params={"priority": "snapshot", "wait": "true"},
            files={"snapshot": (SNAPSHOT, file)},
            timeout=TIMEOUT,
        )
    response.raise_for_status()
    points = client.count(collection, exact=True).count
    if points != manifest["points"]:
        raise RuntimeError(f"Restored {points} points, but the backup had {manifest['points']}")
    create = models.CreateAlias(collection_name=collection, alias_name=alias)
    client.update_collection_aliases([models.CreateAliasOperation(create_alias=create)])
    data.mkdir(parents=True, exist_ok=True)
    for name in files:
        shutil.copyfile(folder / name, data / name)
    return points


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--restore", type=Path, metavar="FOLDER")
    args.add_argument("--into", type=Path, help="data folder to restore into")
    args.add_argument("--qdrant", help="Qdrant to restore into")
    options = args.parse_args()
    url = options.qdrant or config.service_url("QDRANT_URL", 6333)
    client = QdrantClient(url, timeout=TIMEOUT)
    data = config.ROOT / "data"
    if options.restore:
        if options.into is None:
            args.error("--restore needs --into")
        points = restore(options.restore, options.into, client, url)
        print(f"Restored {points} points and the registry into {options.into}")
    else:
        folder = back_up(data / "backups" / f"{datetime.now():%Y%m%d-%H%M%S}", data, client, url)
        print(f"Backup written to {folder}")


if __name__ == "__main__":
    main()
