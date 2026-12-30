"""Ask a question from the command line.

Run: uv run python -m rag.query.ask "How long can a probation period be?"
"""

import argparse
import hashlib
import sys
from collections.abc import Callable
from functools import partial

from qdrant_client import QdrantClient

from rag import config
from rag.ingest.clean import TENANT
from rag.providers.embedder import LocalEmbedder
from rag.providers.llm import OllamaLLM
from rag.providers.reranker import LocalReranker
from rag.query.answer import SYSTEM, Answer, answer
from rag.query.search import Searcher

PROMPT_TOKENS = 600  # room kept for the instructions and the question


def pipeline() -> tuple[Callable[..., Answer], dict]:
    """The answer function for this machine, and a description of its setup."""
    profile, settings = config.profile(), config.models()
    llm_settings, reranking = settings["llm"], settings["reranker"]
    embedder = LocalEmbedder(settings["embedder"]["name"], profile["query_embed_device"])
    searcher = Searcher(QdrantClient(config.service_url("QDRANT_URL", 6333), timeout=60), embedder)
    llm = OllamaLLM(
        profile["llm"],
        config.service_url("OLLAMA_URL", 11434),
        context_tokens=llm_settings["context_tokens"],
        max_output_tokens=llm_settings["max_output_tokens"],
        thinking=llm_settings["thinking"],
    )
    llm.load()  # before the reranker takes the GPU
    reranker = LocalReranker(reranking["name"], profile["rerank_device"])
    tokenizer = embedder.model.tokenizer  # close enough to the LLM's own count for a budget
    budget = llm_settings["context_tokens"] - llm_settings["max_output_tokens"] - PROMPT_TOKENS
    ask = partial(
        answer,
        searcher=searcher,
        reranker=reranker,
        llm=llm,
        count=lambda text: len(tokenizer.encode(text)),
        pool=profile["rerank_candidates"],
        keep=reranking["keep"],
        not_found_below=reranking["not_found_below"],
        budget=budget,
    )
    setup = {
        "profile": profile["name"],
        "collection": searcher.collection,
        "embedding_model": embedder.name,
        "reranker": reranker.name,
        "rerank_pool": profile["rerank_candidates"],
        "not_found_below": reranking["not_found_below"],
        "llm": llm.name,
        "evidence_tokens": budget,
        "prompt": hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest()[:12],
    }
    return ask, setup


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("question")
    args.add_argument("--group", action="append", help="access group; repeat for several (default: all)")
    options = args.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ask, _ = pipeline()
    result = ask(options.question, tenant=TENANT, groups=options.group or ["all"])
    print(f"\n{result.text}\n")
    for c in result.citations:
        page = f", page {c.page}" if c.page else ""
        print(f"[{c.id}] {c.doc_id}{page}: {' > '.join(c.section_path)}")


if __name__ == "__main__":
    main()
