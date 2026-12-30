"""Read, add to and validate the golden set.

Run: uv run python -m rag.golden

A passage is checked against the cleaned document, ignoring differences in spacing, so labels do not
depend on how documents are chunked.
"""

import json
import sys
from pathlib import Path

from rag import config
from rag.ingest.extract import load_parsed, read_metadata

SPLITS = ("dev", "heldout")
FIELDS = ("id", "question", "answerable", "relevant", "reference_answer", "type", "user_groups")
MIN_QUESTIONS = 50
MIN_UNANSWERABLE = 0.15
HELDOUT_RANGE = (0.25, 0.35)
HELDOUT_PER_TEN = 3


def squash(text: str) -> str:
    return " ".join(text.split())


def load(folder: Path) -> dict[str, list[dict]]:
    result = {}
    for split in SPLITS:
        path = folder / f"{split}.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        result[split] = [json.loads(line) for line in lines if line.strip()]
    return result


def next_id(folder: Path) -> str:
    numbers = [int(i["id"][1:]) for items in load(folder).values() for i in items if i["id"][1:].isdigit()]
    return f"q{max(numbers, default=0) + 1:03}"


def append(folder: Path, item: dict) -> str:
    """Add a question to the split that needs it, so both kinds stay near 30% held out."""
    same = {
        split: sum(i["answerable"] == item["answerable"] for i in items)
        for split, items in load(folder).items()
    }
    total = sum(same.values()) + 1
    split = "heldout" if same["heldout"] < total * HELDOUT_PER_TEN // 10 else "dev"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{split}.jsonl").open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")
    return split


def validate(sets: dict[str, list[dict]], documents: dict[str, str]) -> list[str]:
    """Problems found, one sentence each. An empty list means the set passes."""
    problems, ids, questions = [], set(), {}
    texts: dict[str, str] = {}
    items = [item for split in SPLITS for item in sets.get(split, [])]
    for item in items:
        name = item.get("id", "?")
        missing = [f for f in FIELDS if f not in item]
        if missing:
            problems.append(f"{name}: missing {', '.join(missing)}")
            continue
        if name in ids:
            problems.append(f"{name}: id used twice")
        ids.add(name)
        question = squash(item["question"]).casefold()
        if question in questions and questions[question] != name:
            problems.append(f"{name}: same question as {questions[question]}")
        questions.setdefault(question, name)
        if not item["user_groups"]:
            problems.append(f"{name}: user_groups is empty")
        if not item["answerable"]:
            if item["relevant"]:
                problems.append(f"{name}: an unanswerable question must have no passages")
            continue
        if not item["relevant"] or not str(item["reference_answer"]).strip():
            problems.append(f"{name}: an answerable question needs a passage and a reference answer")
        for entry in item["relevant"]:
            doc_id, passage = entry.get("doc_id"), squash(entry.get("passage", ""))
            if doc_id not in documents:
                problems.append(f"{name}: no document {doc_id}")
                continue
            texts.setdefault(doc_id, squash(documents[doc_id]))
            if not passage or passage not in texts[doc_id]:
                problems.append(f"{name}: passage not found in {doc_id}")

    if len(items) < MIN_QUESTIONS:
        problems.append(f"only {len(items)} questions, at least {MIN_QUESTIONS} are needed")
    if items:
        unanswerable = sum(not i.get("answerable", True) for i in items) / len(items)
        if unanswerable < MIN_UNANSWERABLE:
            problems.append(f"{unanswerable:.0%} unanswerable, at least {MIN_UNANSWERABLE:.0%} are needed")
        held = len(sets.get("heldout", [])) / len(items)
        if not HELDOUT_RANGE[0] <= held <= HELDOUT_RANGE[1]:
            problems.append(f"{held:.0%} held out, it should be about 30%")
    return problems


def cleaned_documents(folder: Path) -> dict[str, str]:
    documents = {}
    for path in folder.glob("*.parquet"):
        doc = load_parsed(folder, read_metadata(path)["doc_id"])
        documents[doc.doc_id] = "\n\n".join(b.text for b in doc.blocks)
    return documents


def main() -> None:
    sets = load(config.ROOT / "evals" / "golden")
    problems = validate(sets, cleaned_documents(config.ROOT / "data" / "clean"))
    for problem in problems:
        print(ascii(problem)[1:-1])
    print(f"dev {len(sets['dev'])}, heldout {len(sets['heldout'])}, problems {len(problems)}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
