"""The calibration set, labelling, the judge and agreement."""

import json

import pytest

from rag.judging import agreement, alter_number, excerpt, label, load_labels, make_set, read_jsonl
from rag.providers.judge import OllamaJudge, parse_verdict


def row(n, *, cites_gold=True, found=True):
    return {
        "id": f"q{n:03}",
        "question": f"question {n}?",
        "found": found,
        "answer": "The limit is 80 dollars [S2].",
        "cites_the_passage": cites_gold,
        "citations": [{"id": "S2"}],
        "context": [
            {"doc_id": "s/a", "text": "other"},
            {"doc_id": "s/b", "text": "The limit is 80 dollars."},
        ],
    }


ROWS = [row(n, cites_gold=n >= 5) for n in range(60)] + [row(99, found=False)]


def test_the_set_mixes_doubtful_altered_and_ordinary_answers():
    items = make_set(ROWS, size=30, altered=8, seed=0)
    assert len(items) == 30 and len({i["id"] for i in items}) == 30
    assert {f"q{n:03}" for n in range(5)} <= {i["id"] for i in items}  # every doubtful one
    assert "q099" not in {i["id"] for i in items}  # nothing was answered
    changed = [i for i in items if i["kind"] == "altered"]
    assert len(changed) == 8
    assert all("80" not in i["answer"] and "[S2]" in i["answer"] for i in changed)
    assert items[0]["passages"] == [{"id": "S2", "doc_id": "s/b", "text": "The limit is 80 dollars."}]
    assert items == make_set(ROWS, size=30, altered=8, seed=0)


def test_only_a_number_the_passage_states_is_changed():
    assert alter_number("Pay is 80 [S80].", "Pay is 80.") == "Pay is 120 [S80]."
    assert alter_number("See AC-11 from 2024.", "AC-11 from 2024") is None
    assert alter_number("There are 7 steps.", "The steps are listed.") is None


def test_labels_are_saved_and_labelling_resumes(tmp_path):
    items = make_set(ROWS, size=10, altered=2, seed=0)
    labels = tmp_path / "labels.jsonl"
    keys = iter(["p", "x", "f", "s", "q"])
    label(items, labels, ask=lambda _: next(keys), show=lambda _: None)
    assert [x["pass"] for x in read_jsonl(labels)] == [True, False]
    shown = []
    label(items, labels, ask=lambda _: "q", show=shown.append)
    assert any("8 left" in line for line in shown)


def test_only_the_closest_sentences_are_shown_until_more_is_asked_for(tmp_path):
    body = (
        "Laptops are replaced yearly. Tips are allowed up to 20%. Parking is free. Cash tips need no receipt."
    )
    text = f"Expenses > Meals\n\n{body}"
    header, chosen = excerpt(text, "is there a cap on tips? Tips are allowed up to 30%.", limit=2)
    assert header == "Expenses > Meals"
    assert chosen == ["Tips are allowed up to 20%.", "Cash tips need no receipt."]

    item = {"id": "q1", "question": "cap on tips?", "answer": "Up to 30% of tips [S1].",
            "passages": [{"id": "S1", "doc_id": "s/a", "text": text}]}  # fmt: skip
    shown = []
    keys = iter(["m", "f"])
    label([item], tmp_path / "labels.jsonl", ask=lambda _: next(keys), show=shown.append)
    first, _, everything = "\n".join(shown).partition("FULL PASSAGES")
    assert "Parking" not in first and "Parking" in everything


def test_a_persons_label_wins_and_drafted_ones_are_counted(tmp_path):
    human, drafted = tmp_path / "h.jsonl", tmp_path / "d.jsonl"
    human.write_text('{"id": "a", "pass": false}\n', encoding="utf-8")
    drafted.write_text('{"id": "a", "pass": true}\n{"id": "b", "pass": true}\n', encoding="utf-8")
    assert load_labels(human, drafted) == ({"a": False, "b": True}, {"human": 1, "drafted": 1})


def test_agreement_is_split_by_what_the_human_said():
    human = {"a": True, "b": True, "c": False, "d": False}
    result = agreement(human, {"a": True, "b": False, "c": False, "d": True})
    assert result == {
        "labelled": 4,
        "agreement": 0.5,
        "human_fails": 2,
        "fails_caught": 0.5,
        "passes_kept": 0.5,
    }


def test_a_verdict_must_be_pass_or_fail():
    assert parse_verdict(json.dumps({"reason": "r", "verdict": "fail"})) == (False, "r")
    with pytest.raises(ValueError):
        parse_verdict("looks fine to me")


@pytest.mark.slow
@pytest.mark.ollama
@pytest.mark.usefixtures("ollama_models")
def test_the_real_judge_tells_a_supported_answer_from_a_wrong_number():
    from rag import config

    judge = OllamaJudge(config.models()["judge"]["name"], config.service_url("OLLAMA_URL", 11434))
    passages = [{"id": "S1", "text": "Team meals are limited to 80 dollars per person."}]
    question = "What is the limit for a team meal?"
    assert judge.check(question, "80 dollars per person [S1].", passages)[0]
    assert not judge.check(question, "120 dollars per person [S1].", passages)[0]
