"""Retrieval scores."""

import json
import math

import pytest

from rag.evaluate import covers, evaluate, score
from rag.query.search import Hit


def hit(doc_id, text):
    return Hit(chunk_id=text, doc_id=doc_id, text=text, section_path=[], page=None, score=1.0)


PASSAGE = "Salaries are paid on the last working day of each month."


def test_a_chunk_covers_a_passage_it_holds_or_holds_most_of():
    assert covers(f"Pay\n\n{PASSAGE} Bonuses follow.", PASSAGE)
    assert covers("Salaries are paid on the last working day", PASSAGE)  # cut by a chunk boundary
    assert not covers("Salaries are reviewed each year.", PASSAGE)


def test_scores_by_hand():
    wanted = [("s/a", PASSAGE), ("s/b", "Holidays need approval.")]
    hits = [hit("s/x", PASSAGE), hit("s/a", PASSAGE), hit("s/a", PASSAGE + " Again.")]
    hits += [hit("s/y", str(n)) for n in range(9)] + [hit("s/b", "Holidays need approval.")]
    result = score(hits, wanted)
    assert result["recall@10"] == 0.5  # the second passage is at rank 13
    assert result["recall@50"] == 1.0
    assert result["mrr"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert result["ndcg@10"] == pytest.approx((1 / math.log2(3)) / ideal)


def test_a_run_averages_answerable_questions_and_records_its_setup(tmp_path):
    items = [
        {"id": "q1", "question": "pay?", "answerable": True, "user_groups": ["all"],
         "relevant": [{"doc_id": "s/a", "passage": PASSAGE}]},
        {"id": "q2", "question": "pets?", "answerable": False, "user_groups": ["all"], "relevant": []},
    ]  # fmt: skip
    path = evaluate(
        items, lambda question, groups: [hit("s/a", PASSAGE)], tmp_path,
        name="dense", setup={"profile": "p"},
    )  # fmt: skip
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["metrics"]["recall@10"] == 1.0
    assert (saved["questions"], saved["profile"], saved["name"]) == (1, "p", "dense")
    assert saved["per_question"][0]["first_rank"] == 1
    assert "p95" in saved["latency_ms"]


def test_no_questions_is_an_error_not_a_score(tmp_path):
    with pytest.raises(ValueError, match="no answerable questions"):
        evaluate([], lambda *_: [], tmp_path, name="dense", setup={})
