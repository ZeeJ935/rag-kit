"""Turn reranked hits into the reference block the model reads."""

import re
from collections.abc import Callable

from rag.query.search import Hit

MARKER = re.compile(r"<(?=/?passage)", re.IGNORECASE)


def block(key: str, hit: Hit) -> str:
    # Document text must not be able to open or close a block of its own.
    return f'<passage id="{key}">\n{MARKER.sub("&lt;", hit.full_text)}\n</passage>'


def build_context(hits: list[Hit], *, budget: int, count: Callable[[str], int]) -> tuple[str, dict[str, Hit]]:
    """Best first within the token budget, without repeats, one document's passages together."""
    chosen, seen, spent = [], set(), 0
    for hit in hits:
        text = " ".join(hit.text.split())
        if text in seen:
            continue
        spent += count(block("S00", hit))
        if spent > budget:
            break
        seen.add(text)
        chosen.append(hit)
    first = {}
    for rank, hit in enumerate(chosen):
        first.setdefault(hit.doc_id, rank)
    chosen.sort(key=lambda hit: first[hit.doc_id])  # stable, so rank order holds within a document
    used = {f"S{n}": hit for n, hit in enumerate(chosen, 1)}
    return "\n\n".join(block(key, hit) for key, hit in used.items()), used
