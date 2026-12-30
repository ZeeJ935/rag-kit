"""Write golden set questions by searching the documents and picking sentences.

Run: uv run python -m rag.label

The search is a plain keyword search, only for finding passages. It is not the pipeline's retrieval.
"""

import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from rag import config, golden
from rag.ingest.chunk import load_chunks
from rag.ingest.extract import read_metadata

RESULTS = 8
WORD = re.compile(r"\w+")


def words(text: str) -> list[str]:
    return WORD.findall(text.casefold())


class Search:
    """BM25 over (doc_id, section path, text) rows."""

    def __init__(self, rows: list[tuple[str, list[str], str]]):
        self.rows = rows
        self.lengths = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, (doc_id, path, text) in enumerate(rows):
            counts = Counter(words(" ".join([doc_id, *path, text])))
            self.lengths.append(sum(counts.values()))
            for word, count in counts.items():
                self.postings[word].append((index, count))

    def top(self, query: str, limit: int = RESULTS) -> list[tuple[str, list[str], str]]:
        scores: Counter = Counter()
        average = sum(self.lengths) / max(1, len(self.lengths))
        for word in set(words(query)):
            found = self.postings.get(word, [])
            rarity = math.log(1 + (len(self.rows) - len(found) + 0.5) / (len(found) + 0.5))
            for index, count in found:
                scale = count + 1.2 * (0.25 + 0.75 * self.lengths[index] / average)
                scores[index] += rarity * count * 2.2 / scale
        return [self.rows[index] for index, _ in scores.most_common(limit)]


def units(text: str) -> list[str]:
    """Sentences, and table rows or list lines, that a passage can be picked from."""
    return [part for line in text.splitlines() for part in re.split(r"(?<=[.!?])\s+", line.strip()) if part]


def pick_passage(search: Search, documents: dict[str, str], ask: Callable, show: Callable) -> dict | None:
    """One supporting passage, or None when the question has no answer in the documents."""
    while True:
        query = ask("Search words (u = no answer exists, s = skip this question): ").strip()
        if query in ("u", "s"):
            return {"choice": query}
        results = search.top(query)
        for number, (doc_id, path, text) in enumerate(results, 1):
            show(f"\n[{number}] {doc_id}  |  {' > '.join(path)}\n    {golden.squash(text)[:240]}")
        choice = ask("\nResult number (Enter = search again): ").strip()
        if not (choice.isdigit() and 0 < int(choice) <= len(results)):
            continue
        doc_id, _, text = results[int(choice) - 1]
        parts = units(text)
        for number, part in enumerate(parts, 1):
            show(f"  {number:>3}  {part}")
        span = re.fullmatch(r"\s*(\d+)(?:\s*-\s*(\d+))?\s*", ask("Supporting lines, e.g. 3 or 3-5: "))
        if not span:
            continue
        first, last = int(span[1]), int(span[2] or span[1])
        passage = " ".join(parts[first - 1 : last]) if 0 < first <= last <= len(parts) else ""
        if passage and golden.squash(passage) in golden.squash(documents[doc_id]):
            return {"doc_id": doc_id, "passage": passage}
        show("Those lines are not one continuous passage in the document. Pick fewer lines.")


def label(
    folder: Path,
    search: Search,
    documents: dict[str, str],
    ask: Callable = input,
    show: Callable = print,
) -> None:
    """Ask for questions until an empty one. Each is saved as soon as it is complete."""
    while True:
        counts = {split: len(items) for split, items in golden.load(folder).items()}
        show(f"\nSaved: {counts['dev']} dev, {counts['heldout']} held out.")
        question = ask("Question, in your own words (Enter = stop): ").strip()
        if not question:
            return
        passages, choice = [], ""
        while True:
            picked = pick_passage(search, documents, ask, show)
            if "choice" in picked:
                choice = picked["choice"]
                break
            passages.append(picked)
            if not ask("Another passage is needed? (y / Enter = no): ").strip().lower().startswith("y"):
                break
        if choice == "s" or (choice == "u" and passages):
            show("Not saved.")
            continue
        item = {
            "id": golden.next_id(folder),
            "question": question,
            "answerable": choice != "u",
            "relevant": passages,
            "reference_answer": "",
            "type": "unanswerable",
            "user_groups": ["all"],
        }
        if passages:
            while not item["reference_answer"]:
                item["reference_answer"] = ask("Correct answer, briefly: ").strip()
            item["type"] = ask("Type (lookup, table, multi, howto; Enter = lookup): ").strip() or "lookup"
        golden.append(folder, item)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = config.ROOT / "data"
    print("Loading documents...")
    rows = []
    for path in sorted((data / "chunks").glob("*.parquet")):
        doc_id = read_metadata(path)["doc_id"]
        rows += [(doc_id, c.section_path, c.text) for c in load_chunks(data / "chunks", doc_id)]
    try:
        label(config.ROOT / "evals" / "golden", Search(rows), golden.cleaned_documents(data / "clean"))
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Finished questions are saved.")


if __name__ == "__main__":
    main()
