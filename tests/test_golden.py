"""Golden set validation and the labelling tool."""

from rag.golden import append, load, validate
from rag.label import Search, label, units

DOCS = {"s/pay.md": "Pay\n\nSalaries are paid monthly. Expenses are paid weekly.", "s/leave.md": "Leave"}


def item(n, *, answerable=True, **changes):
    base = {
        "id": f"q{n:03}",
        "question": f"Question number {n}?",
        "answerable": answerable,
        "relevant": [{"doc_id": "s/pay.md", "passage": "Salaries are paid monthly."}] if answerable else [],
        "reference_answer": "Monthly" if answerable else "",
        "type": "lookup",
        "user_groups": ["all"],
    }
    return {**base, **changes}


def full_set():
    items = [item(n) for n in range(42)] + [item(n, answerable=False) for n in range(42, 50)]
    heldout = items[:12] + items[42:45]
    return {"dev": [i for i in items if i not in heldout], "heldout": heldout}


def test_a_complete_set_passes():
    assert validate(full_set(), DOCS) == []


def test_each_kind_of_mistake_is_reported():
    bad = [
        item(1, relevant=[{"doc_id": "s/nope.md", "passage": "x"}]),
        item(2, relevant=[{"doc_id": "s/pay.md", "passage": "Salaries are paid daily."}]),
        item(3, relevant=[]),
        item(4, reference_answer=" "),
        item(5, answerable=False, relevant=[{"doc_id": "s/pay.md", "passage": "Salaries"}]),
        item(6, user_groups=[]),
        item(7),
        item(7, question="Another?"),
        item(8, question="question  NUMBER 7?"),
        {"id": "q009"},
    ]
    problems = "\n".join(validate({"dev": bad, "heldout": []}, DOCS))
    for expected in (
        "q001: no document s/nope.md",
        "q002: passage not found",
        "q003: an answerable question needs",
        "q004: an answerable question needs",
        "q005: an unanswerable question",
        "q006: user_groups",
        "q007: id used twice",
        "q008: same question as q007",
        "q009: missing",
        "only 10 questions",
        "held out",
    ):
        assert expected in problems


def test_passages_match_across_line_breaks():
    spaced = item(0, relevant=[{"doc_id": "s/pay.md", "passage": "Pay Salaries are  paid monthly."}])
    assert not any("q000" in p for p in validate({"dev": [spaced], "heldout": []}, DOCS))


def test_appending_keeps_three_in_ten_held_out_for_each_kind(tmp_path):
    for n in range(20):
        append(tmp_path, item(n))
    for n in range(20, 30):
        append(tmp_path, item(n, answerable=False))
    saved = load(tmp_path)
    assert sum(i["answerable"] for i in saved["heldout"]) == 6
    assert sum(not i["answerable"] for i in saved["heldout"]) == 3
    assert len(saved["dev"]) == 21


def test_search_and_passage_units():
    rows = [("s/a", ["Pay"], "Salaries are paid monthly."), ("s/b", ["Leave"], "Holidays need approval.")]
    assert Search(rows).top("when are salaries paid")[0][0] == "s/a"
    assert units("One. Two!\n\n| a | b |\n| 1 | 2 |") == ["One.", "Two!", "| a | b |", "| 1 | 2 |"]


def test_labelling_one_of_each_kind(tmp_path):
    answers = iter(
        [
            "When is pay day?",  # question
            "salaries monthly",  # search
            "1",  # result
            "2",  # sentences
            "",  # no more passages
            "Every month",  # reference answer
            "lookup",
            "Do we offer a pet allowance?",
            "u",
            "",
        ]
    )
    text = "Pay\n\nSalaries are paid monthly."
    search = Search([("s/pay.md", ["Pay"], text)])
    label(tmp_path, search, {"s/pay.md": text}, ask=lambda _: next(answers), show=lambda *_: None)
    saved = [i for items in load(tmp_path).values() for i in items]
    first = next(i for i in saved if i["answerable"])
    assert first["relevant"] == [{"doc_id": "s/pay.md", "passage": "Salaries are paid monthly."}]
    assert first["reference_answer"] == "Every month"
    assert [i["relevant"] for i in saved if not i["answerable"]] == [[]]
    assert len({i["id"] for i in saved}) == 2
