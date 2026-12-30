"""Find documents that are almost the same. Reports only: nothing is hidden or removed.

Run: uv run python -m rag.ingest.near_duplicates

Candidates come from MinHash over runs of five words and are confirmed by exact overlap. Only
documents with the same tenant and access groups are compared, so a later decision to hide one could
never hide it from someone who may not see the other.
"""

import json
from itertools import combinations

from datasketch import MinHash, MinHashLSH

from rag import config
from rag.golden import cleaned_documents
from rag.registry import Registry

SHINGLE = 5
PERMUTATIONS = 128
THRESHOLD = 0.7
MIN_SHINGLES = 50  # shorter texts look alike by chance


def shingles(text: str) -> set[str]:
    words = text.lower().split()
    return {" ".join(words[i : i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def find_pairs(
    documents: dict[str, str], access: dict[str, tuple], *, threshold: float = THRESHOLD
) -> list[tuple[str, str, float]]:
    """(first, second, share of five-word runs in common), most alike first."""
    sets = {doc_id: s for doc_id, text in documents.items() if len(s := shingles(text)) >= MIN_SHINGLES}
    # Looser than the threshold: the estimate can fall short of the real overlap.
    index, hashes = MinHashLSH(threshold=max(threshold - 0.2, 0.1), num_perm=PERMUTATIONS), {}
    for doc_id, found in sorted(sets.items()):
        hashes[doc_id] = MinHash(num_perm=PERMUTATIONS)
        hashes[doc_id].update_batch([s.encode("utf-8") for s in found])
        index.insert(doc_id, hashes[doc_id])
    candidates = {
        pair for doc_id in sets for other in index.query(hashes[doc_id])
        for pair in combinations(sorted({doc_id, other}), 2)
    }  # fmt: skip
    pairs = []
    for first, second in candidates:
        if access[first] != access[second]:
            continue
        similarity = len(sets[first] & sets[second]) / len(sets[first] | sets[second])
        if similarity >= threshold:
            pairs.append((first, second, round(similarity, 3)))
    return sorted(pairs, key=lambda p: (-p[2], p[0], p[1]))


def main() -> None:
    data = config.ROOT / "data"
    documents = cleaned_documents(data / "clean")
    with Registry(data / "registry.db") as registry:
        live = registry.live_documents()
        documents = {d: t for d, t in documents.items() if d in live and not registry.canonical_of(d)}
        access = {d: (registry.document(d)["tenant"], tuple(registry.acl_groups(d))) for d in documents}
    pairs = find_pairs(documents, access)
    out = data / "near_duplicates.jsonl"
    out.write_text(
        "".join(json.dumps({"first": a, "second": b, "similarity": s}) + "\n" for a, b, s in pairs),
        encoding="utf-8",
    )
    print(f"{len(documents)} documents, {len(pairs)} near-duplicate pairs written to {out}")


if __name__ == "__main__":
    main()
