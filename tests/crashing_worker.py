"""A worker that dies on purpose. Run by test_worker.py in its own process."""

import os
import sys
from pathlib import Path

from qdrant_client import QdrantClient
from test_upsert import URL, FakeEmbedder

from rag.ingest import upsert
from rag.registry import Registry


class Dying(FakeEmbedder):
    def __init__(self, on_call: int, on_text: str):
        super().__init__()
        self.calls, self.on_call, self.on_text = 0, on_call, on_text

    def embed_documents(self, texts):
        self.calls += 1
        if self.calls == self.on_call or (self.on_text and any(self.on_text in t for t in texts)):
            os._exit(9)  # as sudden as a power cut: no clean-up runs
        return super().embed_documents(texts)


def main() -> None:
    folder, collection, mode, value = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    upsert.EMBED_AHEAD = int(sys.argv[5])
    with Registry(folder / "r.db") as registry:
        if mode == "before-complete":
            registry.complete = lambda *a, **k: os._exit(9)  # written to Qdrant, not yet recorded
        registry.reclaim()
        embedder = Dying(int(value) if mode == "call" else 0, value if mode == "text" else "")
        upsert.run_jobs(
            registry, QdrantClient(URL, timeout=30), collection, embedder,
            folder / "clean", folder / "chunks", chunking_version=1,
        )  # fmt: skip


if __name__ == "__main__":
    main()
