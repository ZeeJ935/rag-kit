"""Finding documents that are almost the same."""

from rag.ingest.near_duplicates import find_pairs

BASE = " ".join(f"word{i}" for i in range(400))


def test_near_copies_are_paired_and_different_texts_are_not():
    documents = {
        "s/a": BASE,
        "s/b": BASE.replace("word7 ", "changed "),
        "s/c": " ".join(f"other{i}" for i in range(400)),
        "s/tiny": "too short to compare",
        "s/tiny2": "too short to compare",
    }
    access = dict.fromkeys(documents, ("t", ("all",)))
    ((first, second, similarity),) = find_pairs(documents, access, threshold=0.7)
    assert (first, second) == ("s/a", "s/b") and 0.9 < similarity < 1


def test_documents_with_different_access_are_never_paired():
    documents = {"s/a": BASE, "s/b": BASE}
    assert find_pairs(documents, {"s/a": ("t", ("all",)), "s/b": ("t", ("hr",))}, threshold=0.7) == []
    assert find_pairs(documents, {"s/a": ("t", ("all",)), "s/b": ("u", ("all",))}, threshold=0.7) == []
