"""Reviewing drafted questions before they count."""

import json

from rag.golden import load
from rag.review import review


def draft(n, question):
    return {
        "draft_id": f"d{n}",
        "question": question,
        "answerable": True,
        "relevant": [{"doc_id": "s/a", "passage": "Paid monthly."}],
        "reference_answer": "Monthly",
        "type": "lookup",
    }


def test_only_accepted_drafts_enter_the_golden_set_and_none_is_asked_twice(tmp_path):
    drafts, golden = tmp_path / "drafts.jsonl", tmp_path / "golden"
    lines = [draft(1, "One?"), draft(2, "Two?"), draft(3, "Three?"), draft(4, "Four?")]
    drafts.write_text("".join(json.dumps(d) + "\n" for d in lines), encoding="utf-8")
    answers = iter(["a", "e", "Two, reworded?", "a", "r", "q"])
    review(drafts, golden, ask=lambda _: next(answers), show=lambda *_: None)

    saved = [i for items in load(golden).values() for i in items]
    assert [(i["question"], i["origin"]) for i in saved] == [
        ("One?", "drafted"),
        ("Two, reworded?", "drafted"),
    ]
    assert all(i["user_groups"] == ["all"] and i["id"] for i in saved)

    asked = []
    review(drafts, golden, ask=lambda _: "q", show=lambda text="": asked.append(text))
    shown = "\n".join(asked)
    assert "Four?" in shown and "Three?" not in shown and "One?" not in shown
