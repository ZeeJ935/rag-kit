"""Calibrate the judge against human labels, then measure faithfulness with it.

Run:  uv run python -m rag.judging label    you pass or fail 50 answers (the set is made on first use)
      uv run python -m rag.judging run      the judge does the same, and agreement is reported
"""

import argparse
import json
import random
import re
import sys
import textwrap
import tomllib
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from rag import config
from rag.evaluate import git_state
from rag.providers.judge import OllamaJudge

SIZE, ALTERED, SEED = 50, 12, 0
SET = config.ROOT / "notes" / "judge_set.jsonl"
LABELS = config.ROOT / "evals" / "golden" / "judge_labels.jsonl"
# Accepted in place of a person's labels where there is none. See docs/decisions.md.
DRAFTED = config.ROOT / "notes" / "judge_labels_drafted.jsonl"
RESULTS = config.ROOT / "evals" / "results"
PROMPT = "[p]ass  [f]ail  [s]kip  [m]ore  [q]uit: "
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
COMMON = frozenset(
    "a an and are as at be by can do does for from how i if in is it its not of on or our should "
    "that the their them there these they this to up we what when which who will with you your".split()
)
# A number that is not part of a name such as AC-11, S2 or 3.1.
NUMBER = re.compile(r"(?<![\w.\-])\d+(?![\w\-]|\.\d)")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cited_passages(row: dict) -> list[dict]:
    """Citation S3 is the third passage the model was given."""
    return [{"id": c["id"], **row["context"][int(c["id"][1:]) - 1]} for c in row["citations"]]


def alter_number(answer: str, passages: str) -> str | None:
    """The answer with one number made wrong, or None if it states no number from its passages."""
    known = set(NUMBER.findall(passages))
    for match in NUMBER.finditer(answer):
        value = int(match[0])
        wrong = str(value + max(2, value // 2))
        if match[0] in known and wrong not in known and not 1900 <= value <= 2100:
            return answer[: match.start()] + wrong + answer[match.end() :]
    return None


def make_set(rows: list[dict], *, size: int, altered: int, seed: int) -> list[dict]:
    """Every doubtful answer, some deliberately broken ones, and ordinary ones to fill up."""
    rng = random.Random(seed)

    def item(row: dict, answer: str, kind: str) -> dict:
        passages = cited_passages(row)
        return {"id": row["id"], "kind": kind, "question": row["question"], "answer": answer,
                "passages": passages}  # fmt: skip

    answered = [r for r in rows if r["found"] and r["citations"]]
    items = [item(r, r["answer"], "doubtful") for r in answered if not r["cites_the_passage"]]
    others = [r for r in answered if r["cites_the_passage"]]
    rng.shuffle(others)
    changed = []
    for row in others:
        text = " ".join(p["text"] for p in cited_passages(row))
        answer = alter_number(row["answer"], text)
        if answer and len(changed) < altered:
            changed.append(item(row, answer, "altered"))
    used = {i["id"] for i in changed}
    plain = [item(r, r["answer"], "ordinary") for r in others if r["id"] not in used]
    items = (items + changed + plain)[:size]
    rng.shuffle(items)
    return items


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower())) - COMMON


def excerpt(text: str, about: str, limit: int = 3) -> tuple[str, list[str]]:
    """A passage's heading, and its sentences that share most words with the question and answer."""
    header, _, body = text.partition("\n\n")
    sentences = [s.strip() for s in SENTENCE.split(body or header) if s.strip()]
    wanted = words(about)
    ranked = sorted(range(len(sentences)), key=lambda i: -len(words(sentences[i]) & wanted))
    return header, [sentences[i] for i in sorted(ranked[:limit])]


def label(items: list[dict], labels: Path, ask: Callable = input, show: Callable = print) -> None:
    done = {x["id"] for x in read_jsonl(labels)}
    waiting = [i for i in items if i["id"] not in done]
    for number, item in enumerate(waiting):
        show(f"\n{'=' * 100}\n{len(waiting) - number} left\n")
        for passage in item["passages"]:
            header, sentences = excerpt(passage["text"], f"{item['question']} {item['answer']}")
            show(f"--- [{passage['id']}] {header}")
            for sentence in sentences:
                show(textwrap.fill(sentence, 100, initial_indent="  > ", subsequent_indent="    "))
        show(f"\nQuestion: {item['question']}")
        show(textwrap.fill(f"Answer:   {item['answer']}", 100, subsequent_indent="          "))
        show("Pass only if the passages say this, about the same thing the question asks.")
        choice = ""
        while choice not in ("p", "f", "s", "q"):
            choice = ask(PROMPT).strip().lower()
            if choice == "m":
                show("\n----- FULL PASSAGES -----")
                for passage in item["passages"]:
                    show(f"--- [{passage['id']}] {passage['doc_id']}")
                    show(textwrap.fill(passage["text"], 100, replace_whitespace=False) + "\n")
                show(f"Question: {item['question']}\nAnswer:   {item['answer']}")
        if choice == "q":
            return
        if choice != "s":
            labels.parent.mkdir(parents=True, exist_ok=True)
            with labels.open("a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps({"id": item["id"], "pass": choice == "p"}) + "\n")


def agreement(human: dict[str, bool], judge: dict[str, bool]) -> dict:
    def share(ids: list[str]) -> float | None:
        return round(sum(judge[i] == human[i] for i in ids) / len(ids), 3) if ids else None

    fails = [i for i in human if not human[i]]
    return {
        "labelled": len(human),
        "agreement": share(list(human)),
        "human_fails": len(fails),
        "fails_caught": share(fails),
        "passes_kept": share([i for i in human if human[i]]),
    }


def load_labels(human: Path, drafted: Path) -> tuple[dict[str, bool], dict[str, int]]:
    """A person's label wins. The count says how much of the calibration was really checked by one."""
    own = {x["id"]: x["pass"] for x in read_jsonl(human)}
    other = {x["id"]: x["pass"] for x in read_jsonl(drafted) if x["id"] not in own}
    return other | own, {"human": len(own), "drafted": len(other)}


def latest_answers() -> tuple[str, list[dict]]:
    paths = sorted(RESULTS.glob("*-answers.json"))
    if not paths:
        raise SystemExit("No answers yet; run rag.evaluate_answers")
    return paths[-1].name, json.loads(paths[-1].read_text(encoding="utf-8"))["per_question"]


def run() -> None:
    items = read_jsonl(SET)
    human, sources = load_labels(LABELS, DRAFTED)
    if len(human) < len(items) or not items:
        raise SystemExit(f"{len(human)} of {len(items) or SIZE} labelled; run rag.judging label")
    settings = config.models()["judge"]
    if settings["provider"] != "ollama":
        raise SystemExit("Only a local judge is supported")
    judge = OllamaJudge(settings["name"], config.service_url("OLLAMA_URL", 11434))
    verdicts = {}
    for item in items:
        passed, reason = judge.check(item["question"], item["answer"], item["passages"])
        verdicts[item["id"]] = {"pass": passed, "reason": reason, "human": human[item["id"]],
                                "kind": item["kind"]}  # fmt: skip
    calibration = agreement(human, {i: v["pass"] for i, v in verdicts.items()})
    needed = tomllib.loads((config.ROOT / "config" / "gates.toml").read_text(encoding="utf-8"))
    needed = needed["phase1"]["judge_agreement"]
    print(f"calibration: {calibration}  (needs {needed})")
    print(f"labels: {sources['human']} by a person, {sources['drafted']} drafted")
    record = {"name": "judge", "judge": judge.name, **git_state(), "calibration": calibration,
              "needed": needed, "labels": sources, "verdicts": verdicts}  # fmt: skip

    if calibration["agreement"] >= needed:
        source, rows = latest_answers()
        results = {}
        for row in rows:
            if row["found"]:
                passed, reason = judge.check(row["question"], row["answer"], cited_passages(row))
                results[row["id"]] = {"pass": passed, "reason": reason}
        record["answers_file"] = source
        record["faithfulness"] = round(sum(v["pass"] for v in results.values()) / len(results), 3)
        record["answers"] = results
        print(f"faithfulness: {record['faithfulness']} of {len(results)} answers in {source}")
    else:
        print("The judge does not agree with you often enough; its scores are not used.")
    path = RESULTS / f"{datetime.now():%Y%m%d-%H%M%S}-judge.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(path.name)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("step", choices=("label", "run"))
    step = args.parse_args().step
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if step == "run":
        return run()
    if not SET.exists():
        items = make_set(latest_answers()[1], size=SIZE, altered=ALTERED, seed=SEED)
        SET.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    try:
        label(read_jsonl(SET), LABELS)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Labels given so far are saved.")


if __name__ == "__main__":
    main()
