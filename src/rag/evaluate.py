"""Score retrieval on the golden set and write one JSON file per run.

Run: uv run python -m rag.evaluate            (search alone, then reranked, on the dev split)

The held-out split is for phase checks only: add --heldout there and nowhere else.
"""

import argparse
import json
import math
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import torch
from qdrant_client import QdrantClient

from rag import config, golden
from rag.golden import squash
from rag.ingest.clean import TENANT
from rag.providers.embedder import LocalEmbedder
from rag.providers.reranker import LocalReranker
from rag.query.rerank import rerank
from rag.query.search import CANDIDATES, MODES, Hit, Searcher
from rag.registry import Registry

COVERAGE = 0.5  # share of a passage a chunk must hold when a chunk boundary cuts the passage
DEPTH = 50
# name, search mode, how many results the reranker reads (0: no reranking)
RUNS = (
    *((mode, mode, 0) for mode in MODES),
    ("hybrid-rerank50", "hybrid", 50),
    ("hybrid-rerank100", "hybrid", 100),
    ("dense-rerank50", "dense", 50),
)


def covers(chunk_text: str, passage: str) -> bool:
    chunk, passage = squash(chunk_text), squash(passage)
    if passage in chunk:
        return True
    match = SequenceMatcher(None, chunk, passage, autojunk=False).find_longest_match()
    return match.size >= COVERAGE * len(passage)


def score(hits: list[Hit], wanted: list[tuple[str, str]]) -> dict[str, float]:
    """Each wanted (doc_id, passage) counts once, at the best rank that covers it."""
    ranks = []
    for doc_id, passage in wanted:
        rank = next(
            (n for n, h in enumerate(hits, 1) if h.doc_id == doc_id and covers(h.text, passage)), None
        )
        ranks.append(rank)
    found = [r for r in ranks if r]
    gain = sum(1 / math.log2(r + 1) for r in set(found) if r <= 10)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(wanted), 10) + 1))
    return {
        "recall@10": sum(r <= 10 for r in found) / len(wanted),
        "recall@50": sum(r <= 50 for r in found) / len(wanted),
        "mrr": 1 / min(found) if found else 0.0,
        "ndcg@10": gain / ideal,
    }


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(share * len(ordered)) - 1)]


def evaluate(
    items: list[dict],
    search: Callable[[str, list[str]], list[Hit]],
    out: Path,
    *,
    name: str,
    setup: dict,
    canonical: Callable[[str], str | None] = lambda _: None,
) -> Path:
    rows, times = [], []
    for item in items:
        if not item["answerable"]:
            continue  # nothing to retrieve; refusals are scored with generation
        start = time.perf_counter()
        hits = search(item["question"], item["user_groups"])
        times.append((time.perf_counter() - start) * 1000)
        # A duplicate document's chunks are stored under its original.
        wanted = [(canonical(r["doc_id"]) or r["doc_id"], r["passage"]) for r in item["relevant"]]
        result = score(hits, wanted)
        rank = round(1 / result["mrr"]) if result["mrr"] else None
        rows.append({"id": item["id"], "first_rank": rank, **result})
    if not rows:
        raise ValueError("no answerable questions to score; write them with rag.label")
    metrics = {
        key: sum(r[key] for r in rows) / len(rows) for key in ("recall@10", "recall@50", "mrr", "ndcg@10")
    }
    now = datetime.now()
    record = {
        "name": name,
        "time": now.isoformat(timespec="seconds"),
        **setup,
        "questions": len(rows),
        "metrics": metrics,
        "latency_ms": {"p50": percentile(times, 0.5), "p95": percentile(times, 0.95)},
        "per_question": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{now:%Y%m%d-%H%M%S}-{name}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def git_state() -> dict:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=config.ROOT, capture_output=True, encoding="utf-8", check=True
        ).stdout.strip()

    return {"commit": run("rev-parse", "--short", "HEAD"), "uncommitted": bool(run("status", "--porcelain"))}


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--heldout", action="store_true", help="only for a phase gate")
    split = "heldout" if args.parse_args().heldout else "dev"
    items = golden.load(config.ROOT / "evals" / "golden")[split]
    if not any(i["answerable"] for i in items):
        raise SystemExit(f"No answerable questions in the {split} split; write them with rag.label")

    profile, settings = config.profile(), config.models()
    embedder = LocalEmbedder(settings["embedder"]["name"], profile["query_embed_device"])
    searcher = Searcher(QdrantClient(config.service_url("QDRANT_URL", 6333), timeout=60), embedder)
    device = profile["rerank_device"]
    reranker = LocalReranker(settings["reranker"]["name"], device)
    reranker.score("warm up", ["warm up"])  # the first call is slow and would distort the latency
    setup = {
        "profile": profile["name"],
        "split": split,
        "collection": searcher.collection,
        "embedding_model": embedder.name,
        "chunking": settings["chunking"],
        "candidates": CANDIDATES,
        **git_state(),
    }
    with Registry(config.ROOT / "data" / "registry.db") as registry:
        # A gate must also measure the pool this machine really serves with.
        served = profile["rerank_candidates"]
        runs = RUNS
        if served not in (pool for _, mode, pool in RUNS if mode == "hybrid"):
            runs += ((f"hybrid-rerank{served}", "hybrid", served),)
        for name, mode, pool in runs:

            def search(question, groups, mode=mode, pool=pool):
                hits = searcher.search(question, tenant=TENANT, groups=groups, mode=mode, limit=pool or DEPTH)
                return rerank(question, hits, reranker, keep=DEPTH) if pool else hits

            extra = {"mode": mode}
            if pool:
                extra |= {"reranker": reranker.name, "rerank_pool": pool}
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
            path = evaluate(
                items,
                search,
                config.ROOT / "evals" / "results",
                name=name,
                setup={**setup, **extra},
                canonical=registry.canonical_of,
            )
            saved = json.loads(path.read_text(encoding="utf-8"))
            scores = "  ".join(f"{k} {v:.3f}" for k, v in saved["metrics"].items())
            latency = "  ".join(f"{k} {v / 1000:.2f}s" for k, v in saved["latency_ms"].items())
            memory = ""
            if pool and device == "cuda":
                memory = f"  torch peak {torch.cuda.max_memory_reserved() / 1024**3:.1f} GiB"
            print(f"{name:16} {scores}  {latency}{memory}  ({saved['questions']} questions)")
    if len(items) < 200:
        print("Fewer than 200 questions: treat these numbers as rough.")


if __name__ == "__main__":
    main()
