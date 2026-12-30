"""Order search results by reranker score and keep the best."""

from dataclasses import replace

from rag.providers.reranker import Reranker
from rag.query.search import Hit


def rerank(question: str, hits: list[Hit], reranker: Reranker, *, keep: int) -> list[Hit]:
    """The caller chooses the pool by how many hits it passes. Ties keep the search order."""
    if not hits:
        return []
    scores = reranker.score(question, [hit.full_text for hit in hits])
    scored = [replace(hit, score=score) for hit, score in zip(hits, scores, strict=True)]
    return sorted(scored, key=lambda hit: hit.score, reverse=True)[:keep]
