"""One record per question: enough to explain an answer without running it again.

Run: uv run python -m rag.trace            the latest one
     uv run python -m rag.trace <id>       a given one

Traces hold questions and document text, so they stay in data/ beside the documents.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from rag import config

FOLDER = config.ROOT / "data" / "traces"


def write_trace(folder: Path, record: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    day = str(record.get("time", datetime.now().isoformat()))[:10]
    with (folder / f"{day}.jsonl").open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_traces(folder: Path) -> list[dict]:
    """Oldest first."""
    return [
        json.loads(line)
        for path in sorted(folder.glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def explain(record: dict) -> str:
    lines = [
        f"Trace {record['trace_id']}  {record.get('time', '')}  user {record.get('user', '')}",
        f"Question: {record.get('question', '')}",
        f"Filter:   {record.get('filter')}",
        f"Versions: {record.get('versions')}",
        "Time:     " + ", ".join(f"{k} {v} ms" for k, v in record.get("stages_ms", {}).items()),
        f"Tokens:   {record.get('tokens')}",
        f"Outcome:  {record.get('outcome')}",
    ]
    if record.get("error"):
        lines.append(f"Error:    {record['error']}")
    lines.append(f"Answer:   {record.get('answer')}")
    if record.get("model_output") != record.get("answer"):
        lines.append(f"Model wrote: {record.get('model_output')}")
    if record.get("invalid_ids"):
        lines.append(f"Invented citation ids: {record['invalid_ids']}")
    found = [c["chunk_id"] for c in record.get("candidates", [])]
    lines.append(f"\nAfter reranking ({len(found)} candidates; search rank in brackets):")
    for n, hit in enumerate(record.get("reranked", []), 1):
        rank = found.index(hit["chunk_id"]) + 1 if hit["chunk_id"] in found else "?"
        lines.append(f"  {n:2}. {hit['score']:>6.1f} [{rank}]  {hit['doc_id']}")
    lines.append("\nWhat the model read:")
    for passage in record.get("context", []):
        lines.append(f"  [{passage['id']}] {passage['doc_id']}\n      " + " ".join(passage["text"].split()))
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    records = read_traces(FOLDER)
    if len(sys.argv) > 1:
        records = [r for r in records if r["trace_id"].startswith(sys.argv[1])]
    if not records:
        sys.exit("No such trace")
    print(explain(records[-1]))


if __name__ == "__main__":
    main()
