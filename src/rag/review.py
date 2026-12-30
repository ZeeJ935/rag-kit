"""Accept, edit or reject drafted questions. Only accepted ones enter the golden set.

Run: uv run python -m rag.review

A drafted question keeps "origin": "drafted", so scores on drafted and hand-written questions can be
told apart.
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path

from rag import config, golden

DRAFTS = config.ROOT / "notes" / "golden_draft.jsonl"
PROMPT = "[a]ccept  [e]dit question  [n]ew answer  [r]eject  [q]uit: "


def review(drafts: Path, folder: Path, ask: Callable = input, show: Callable = print) -> None:
    rejected_file = drafts.with_suffix(".rejected")
    rejected = set(rejected_file.read_text(encoding="utf-8").split()) if rejected_file.exists() else set()
    accepted = {i.get("draft_id") for items in golden.load(folder).values() for i in items}
    lines = drafts.read_text(encoding="utf-8").splitlines()
    waiting = [d for d in map(json.loads, lines) if d["draft_id"] not in accepted | rejected]
    for number, item in enumerate(waiting, 1):
        while True:
            show(f"\n--- {number} of {len(waiting)} left ---")
            show(f"Question: {item['question']}")
            if item["answerable"]:
                show(f"Answer:   {item['reference_answer']}")
                for entry in item["relevant"]:
                    show(f'From:     {entry["doc_id"]}\n  "{entry["passage"]}"')
            else:
                show("Meant to have NO answer in the documents. Reject it if you know of one.")
            choice = ask(PROMPT).strip().lower()
            if choice == "a":
                golden.append(
                    folder,
                    {"id": golden.next_id(folder), **item, "user_groups": ["all"], "origin": "drafted"},
                )
            elif choice == "r":
                with rejected_file.open("a", encoding="utf-8") as file:
                    file.write(item["draft_id"] + "\n")
            elif choice == "e":
                item["question"] = ask("Question: ").strip() or item["question"]
                continue
            elif choice == "n" and item["answerable"]:
                item["reference_answer"] = ask("Answer: ").strip() or item["reference_answer"]
                continue
            elif choice == "q":
                return
            else:
                continue
            break
    show("\nNo drafts left. Check the set with: uv run python -m rag.golden")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not DRAFTS.exists():
        raise SystemExit(f"No drafts at {DRAFTS}")
    try:
        review(DRAFTS, config.ROOT / "evals" / "golden")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Accepted questions are saved.")


if __name__ == "__main__":
    main()
