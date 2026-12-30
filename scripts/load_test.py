"""Fill a separate Qdrant with synthetic chunks and measure filtered hybrid search.

The synthetic chunks are the real ones repeated with noise added to their vectors, so sizes and text
match the corpus. It reads the real collection and writes only to the test server.

Run (start the test server first; it must not be the real one):
  docker run -d --name rag-load-test --memory 6g -p 127.0.0.1:6353:6333 -p 127.0.0.1:6354:6334 \
      -e QDRANT__TELEMETRY_DISABLED=true -v rag_load_test:/qdrant/storage qdrant/qdrant:v1.21.0
  uv run python scripts/load_test.py --points 1000000

A second run with a larger number adds only the difference.
"""

import argparse
import itertools
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
from qdrant_client import QdrantClient, models

from rag import config
from rag.ingest.upsert import ALIAS, bm25, ensure_collection
from rag.query.search import Searcher

CONTAINER = "rag-load-test"
REAL, TEST, TEST_GRPC = "http://127.0.0.1:6333", "http://127.0.0.1:6353", 6354
MODEL, DIMENSIONS = "load-test", 1024
CHUNKS_PER_DOCUMENT = 27
BATCH, THREADS = 256, 4
NOISE = 0.019  # per dimension; keeps a copy at about 0.85 cosine to its original
QUERIES = 200
# Who is asking, and roughly what share of the chunks they may see.
ASKERS = {
    "everyone (70%)": ("default", ["all"]),
    "one team (19%)": ("default", ["team"]),
    "small group (1%)": ("default", ["small"]),
    "other tenant (10%)": ("other", ["all"]),
}


def access(document: int) -> tuple[str, list[str]]:
    share = (document * 37) % 100  # spread evenly, and the same on every run
    if share < 70:
        return "default", ["all"]
    if share < 80:
        return "other", ["all"]
    return ("default", ["small"]) if share == 80 else ("default", ["team"])


class Vectors:
    """Stands in for the query embedder, so the normal search code is what gets measured."""

    name, dimensions = MODEL, DIMENSIONS

    def __init__(self):
        self.next = None

    def embed_query(self, text):
        return self.next


def noisy(rows: np.ndarray, rng) -> np.ndarray:
    out = rows + rng.normal(0, NOISE, rows.shape).astype(np.float32)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def seed() -> tuple[list[dict], np.ndarray]:
    client = QdrantClient(REAL, timeout=60)
    payloads, vectors, offset = [], [], None
    while True:
        points, offset = client.scroll(ALIAS, limit=1000, offset=offset, with_vectors=["dense"])
        payloads += [p.payload for p in points]
        vectors += [p.vector["dense"] for p in points]
        if offset is None:
            return payloads, np.asarray(vectors, dtype=np.float32)


def connect() -> QdrantClient:
    return QdrantClient(TEST, grpc_port=TEST_GRPC, prefer_grpc=True, timeout=600)


def fill(collection, payloads, vectors, start: int, end: int) -> None:
    mine = threading.local()  # one client per thread: it is not safe to share while uploading

    def send(first: int) -> None:
        if not hasattr(mine, "client"):
            mine.client = connect()
        ids = range(first, min(first + BATCH, end))
        rows = [n % len(payloads) for n in ids]
        points = []
        for n, row, vector in zip(ids, rows, noisy(vectors[rows], np.random.default_rng(first)), strict=True):
            old, document = payloads[row], n // CHUNKS_PER_DOCUMENT
            tenant, groups = access(document)
            payload = old | {"doc_id": f"load/{document}", "tenant": tenant, "acl_groups": groups}
            sparse = bm25(f"{old['header']}\n\n{old['text']}")
            points.append(models.PointStruct(id=n, vector={"dense": vector.tolist(), "bm25": sparse},
                                             payload=payload))  # fmt: skip
        mine.client.upsert(collection, points, wait=True)

    began, done = time.time(), 0
    with ThreadPoolExecutor(THREADS) as pool:
        for _ in pool.map(send, range(start, end, BATCH)):
            done += BATCH
            if done % (BATCH * 200) == 0:
                rate = done / (time.time() - began)
                print(f"{start + done:,} of {end:,} chunks, {rate:,.0f} a second", flush=True)


def wait_until_indexed(client, collection) -> None:
    calm = 0
    while calm < 3:  # green for a while, so the optimiser is really finished
        time.sleep(20)
        info = client.get_collection(collection)
        calm = calm + 1 if info.status == models.CollectionStatus.GREEN else 0
        print(f"{info.status.value}: {info.indexed_vectors_count:,} vectors indexed", flush=True)


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=True).stdout


def percentiles(times: list[float]) -> dict:
    return {f"p{p}_ms": round(float(np.percentile(times, p)) * 1000, 1) for p in (50, 95)}


def measure(searcher, payloads, vectors) -> dict:
    mine = threading.local()
    rng = np.random.default_rng(1)
    rows = rng.integers(0, len(payloads), QUERIES)
    queries = [
        (payloads[r]["header"], v.tolist()) for r, v in zip(rows, noisy(vectors[rows], rng), strict=True)
    ]

    def one(question, vector, tenant, groups) -> tuple[float, int]:
        stub = Vectors()
        stub.next = vector
        if not hasattr(mine, "client"):
            mine.client = connect()  # the client is not safe to share between keyword searches
        own = Searcher.__new__(Searcher)  # one stub per call, so calls can run side by side
        own.client, own.embedder, own.alias = mine.client, stub, searcher.alias
        began = time.perf_counter()
        hits = own.search(question, tenant=tenant, groups=groups, limit=50)
        return time.perf_counter() - began, len(hits)

    results = {}
    for name, (tenant, groups) in ASKERS.items():
        for question, vector in queries[:20]:  # warm up
            one(question, vector, tenant, groups)
        found = [one(q, v, tenant, groups) for q, v in queries]
        results[name] = percentiles([t for t, _ in found]) | {"fewest_hits": min(n for _, n in found)}
    with ThreadPoolExecutor(3) as pool:
        found = list(pool.map(one, *zip(*queries, strict=True), itertools.repeat("default"),
                              itertools.repeat(["all"])))  # fmt: skip
    results["everyone, 3 at once"] = percentiles([t for t, _ in found])
    return results


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--points", type=int, required=True)
    args.add_argument("--start", type=int, help="first chunk to write; 0 after an interrupted run")
    options = args.parse_args()
    end = options.points
    client = connect()
    stub = Vectors()
    collection = "load_test"
    ensure_collection(client, collection, stub, 1)
    payloads, vectors = seed()
    start = client.count(collection, exact=True).count if options.start is None else options.start
    began = time.time()
    if start < end:
        fill(collection, payloads, vectors, start, end)
    uploaded = time.time()
    if (count := client.count(collection, exact=True).count) < end:
        raise SystemExit(f"Only {count:,} of {end:,} chunks are there; run again with --start 0")
    wait_until_indexed(client, collection)
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "profile": config.profile()["name"],
        "chunks": client.count(collection, exact=True).count,
        "added": max(end - start, 0),
        "upload_s": round(uploaded - began),
        "index_wait_s": round(time.time() - uploaded),
        "memory": docker("stats", "--no-stream", "--format", "{{.MemUsage}}", CONTAINER).strip(),
        "disk_gb": round(int(docker("exec", CONTAINER, "du", "-sb", "/qdrant/storage").split()[0]) / 1e9, 1),
        "search": measure(Searcher(client, stub), payloads, vectors),
    }
    out = config.ROOT / "notes" / "load_test.jsonl"
    with out.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
