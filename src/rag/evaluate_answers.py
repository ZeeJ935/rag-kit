"""Answer every golden question and record what happened.

Run: uv run python -m rag.evaluate_answers            (the dev split)

The held-out split is for phase checks only: add --heldout there and nowhere else.
Whether an answer is correct and faithful is judged separately.
"""

import argparse
import json
import sys
from datetime import datetime

from rag import config, golden
from rag.evaluate import covers, git_state, percentile
from rag.ingest.clean import TENANT
from rag.query.ask import pipeline
from rag.registry import Registry


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--heldout", action="store_true", help="only for a phase gate")
    split = "heldout" if args.parse_args().heldout else "dev"
    items = golden.load(config.ROOT / "evals" / "golden")[split]
    ask, setup = pipeline()
    ask("warm up", tenant=TENANT, groups=["all"])
    rows = []
    with Registry(config.ROOT / "data" / "registry.db") as registry:
        for number, item in enumerate(items, 1):
            start = datetime.now()
            result = ask(item["question"], tenant=TENANT, groups=item["user_groups"])
            total = (datetime.now() - start).total_seconds()
            # Time until the first word: everything before the model, plus the model's own wait.
            first = total - (result.reply.total_s - result.reply.first_token_s) if result.reply else total
            context = {hit.chunk_id: hit for hit in result.context}
            wanted = [
                (registry.canonical_of(r["doc_id"]) or r["doc_id"], r["passage"]) for r in item["relevant"]
            ]
            rows.append({
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "reviewed": item.get("reviewed", True),
                "reference_answer": item["reference_answer"],
                "found": result.found,
                "answer": result.text,
                "model_called": result.reply is not None,
                "truncated": bool(result.reply and result.reply.truncated),
                "top_score": result.top_score,
                "citations": [vars(c) for c in result.citations],
                "citations_in_context": all(c.chunk_id in context for c in result.citations),
                "invalid_ids": result.invalid_ids,
                "cites_the_passage": any(
                    context[c.chunk_id].doc_id == doc_id and covers(context[c.chunk_id].text, passage)
                    for c in result.citations
                    for doc_id, passage in wanted
                ),
                "context": [{"doc_id": h.doc_id, "text": h.full_text} for h in result.context],
                "first_token_s": round(first, 2),
                "total_s": round(total, 2),
            })  # fmt: skip
            if number % 10 == 0:
                print(f"{number}/{len(items)}", flush=True)

    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    answered = [r for r in yes if r["found"]]
    share = lambda part, whole: round(len(part) / len(whole), 3) if whole else None  # noqa: E731
    metrics = {
        "correct_refusal": share([r for r in no if not r["found"]], no),
        "refused_without_model": share([r for r in no if not r["model_called"]], no),
        "false_refusal": share([r for r in yes if not r["found"]], yes),
        "answers_citing_the_passage": share([r for r in answered if r["cites_the_passage"]], answered),
        "answers_without_citation": sum(r["found"] and not r["citations"] for r in rows),
        "answers_with_invented_ids": sum(bool(r["invalid_ids"]) for r in rows),
        "all_citations_in_context": all(r["citations_in_context"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
    }
    latency = {
        key: {"p50": percentile([r[key] for r in rows], 0.5), "p95": percentile([r[key] for r in rows], 0.95)}
        for key in ("first_token_s", "total_s")
    }
    now = datetime.now()
    record = {"name": "answers", "time": now.isoformat(timespec="seconds"), "split": split, **setup,
              **git_state(), "questions": len(rows), "metrics": metrics, "latency": latency,
              "per_question": rows}  # fmt: skip
    out = config.ROOT / "evals" / "results" / f"{now:%Y%m%d-%H%M%S}-answers.json"
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps({"metrics": metrics, "latency": latency}, indent=2))
    print(out.name)


if __name__ == "__main__":
    main()
