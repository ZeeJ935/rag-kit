"""Reading traces back."""

from rag.trace import explain, read_traces, write_trace


def test_a_trace_is_stored_and_explained(tmp_path):
    record = {
        "trace_id": "abc", "time": "2026-01-02T03:04:05", "user": "ann", "question": "pay day?",
        "filter": {"tenant": "t", "acl_groups_any": ["all"]}, "outcome": "answered", "answer": "Friday [S1].",
        "versions": {"llm": "m"}, "stages_ms": {"search": 12},
        "reranked": [{"doc_id": "s/a", "chunk_id": "c1", "score": 5.0}],
        "context": [{"id": "S1", "doc_id": "s/a", "chunk_id": "c1", "text": "Pay day is Friday."}],
    }  # fmt: skip
    write_trace(tmp_path, record)
    assert read_traces(tmp_path) == [record]
    text = explain(record)
    for part in ("pay day?", "Friday [S1].", "s/a", "Pay day is Friday.", "5.0", "search 12 ms"):
        assert part in text
