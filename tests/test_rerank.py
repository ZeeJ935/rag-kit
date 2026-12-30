"""Reranking search results."""

from dataclasses import replace

import pytest
import torch

from rag import config
from rag.providers.reranker import LocalReranker
from rag.query.rerank import rerank
from rag.query.search import Hit


def hit(name, text):
    return Hit(chunk_id=name, doc_id=name, text=text, section_path=[], page=None, score=1.0)


class LengthReranker:
    """Scores a text by its length, and remembers what it was asked."""

    def __init__(self):
        self.asked = []

    def score(self, question, texts):
        self.asked.append((question, texts))
        return [float(len(t)) for t in texts]


def test_the_best_scores_come_first_and_only_keep_are_returned():
    hits = [hit("a", "xx"), hit("b", "xxxx"), hit("c", "x"), hit("d", "xxx")]
    reranker = LengthReranker()
    result = rerank("q?", hits, reranker, keep=3)
    assert [(h.chunk_id, h.score) for h in result] == [("b", 4.0), ("d", 3.0), ("a", 2.0)]
    assert reranker.asked == [("q?", ["xx", "xxxx", "x", "xxx"])]


def test_the_model_reads_the_title_and_section_path_with_the_text():
    reranker = LengthReranker()
    result = rerank("q?", [replace(hit("a", "body"), header="Title > Section")], reranker, keep=10)
    assert reranker.asked == [("q?", ["Title > Section\n\nbody"])]
    assert result[0].text == "body"  # what is cited and scored stays the body


def test_equal_scores_keep_the_search_order():
    result = rerank("q?", [hit("first", "xx"), hit("second", "yy")], LengthReranker(), keep=10)
    assert [h.chunk_id for h in result] == ["first", "second"]


def test_nothing_found_means_the_model_is_not_called():
    reranker = LengthReranker()
    assert rerank("q?", [], reranker, keep=10) == []
    assert reranker.asked == []


@pytest.mark.slow
def test_the_real_model_puts_the_answering_passage_first():
    name = config.models()["reranker"]["name"]
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    reranker = LocalReranker(name, device)
    assert reranker.name.startswith(f"{name}@")
    texts = [
        "The office kitchen is cleaned on Fridays.",
        "Travel expenses are reimbursed within thirty days.",
        "Travel between offices should be booked early.",
    ]
    scores = reranker.score("How long until my travel costs are paid back?", texts)
    assert scores.index(max(scores)) == 1
