# Golden set

A person confirms every label. The `.jsonl` files stay out of git because they can quote private documents, so back them up separately.

- `dev.jsonl` (70%): used while tuning.
- `heldout.jsonl` (30%): used only for final phase checks.

One JSON object per line:

```json
{"id": "q001", "question": "How long is parental leave?", "answerable": true, "relevant": [{"doc_id": "hr-handbook", "passage": "exact supporting text"}], "reference_answer": "16 weeks", "type": "lookup", "user_groups": ["staff"]}
```

For an unanswerable question set `answerable` to `false` and leave `relevant` empty. Use real user questions where you can, in the words they use.
