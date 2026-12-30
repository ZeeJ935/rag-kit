# Decisions

Newest first. Record only choices that are costly to reverse.

## 2026-12-30 · Rerank 30 candidates on the 12 GB Windows profile

- **Choice:** `rerank_candidates = 30`, down from 50. The other profiles are unchanged.
- **Reason:** the first word missed the 3.0 s target.
- **Evidence:** chosen on development questions: recall@10 0.892 to 0.916, recall@6 0.892 to 0.880 (83 questions); first word p95 3.53 to 2.84 s (40 questions). On 44 held-out questions: first word p95 3.72 to 2.92 s, recall@10 34 of 35 both times, correct refusal 9 of 9. Held-out had been run before; the setting was not chosen on it.

## 2026-12-30 · Pilot accepted with the large load test outstanding

- **Choice:** close the pilot phase. The owner set aside the 4M-chunk load test.
- **Reason:** the test data does not fit on the system drive, and the index holds about 21,500 chunks.
- **Evidence:** 143 tests passed, including access and delete. On held-out: recall@10 34 of 35, faithfulness by the judge 34 of 35, first word p95 2.92 s, full answer p95 4.8 s. At 1M synthetic chunks, search p95 68 ms, 1.7 GB of memory, 7.9 GB of disk.

## 2026-12-30 · Near-duplicates are reported, not hidden

- **Choice:** the MinHash scan writes a list of pairs and changes nothing in the index.
- **Reason:** most similar pairs are different versions of one legal text, where the differences are the point.
- **Evidence:** 50 sampled pairs at 40% or more shared five-word runs: 2 safe to hide. At 70% or more, 1 of 21; at 99% or more, 1 of 1. Judgements are drafted, not a person's.

## 2026-12-30 · Service accounts, access and traces

- **Choice:** accounts in `data/users.toml` with hashed passwords; groups are read from that file on every request. The service listens on 127.0.0.1 over plain HTTP and keeps sign-in tokens in memory. Each request is traced to `data/traces/`.
- **Reason:** 1 to 3 users on one machine. Serving other machines needs TLS and a different token store first.
- **Evidence:** tests reject groups sent in the request body and apply a group change to the next request.

## 2026-12-30 · Access rules come from a file next to the data

- **Choice:** `data/access.toml` maps the start of a path to groups; the longest match wins and unmatched files are visible to `all`. Sync applies changes to the index without embedding again.
- **Reason:** the sample sources carry no access lists. The file names private folders, so it is not tracked.
- **Evidence:** tests show revoked access disappears from dense, keyword and hybrid search after a sync. A real source with its own access lists would replace the file.

## 2026-12-30 · Search and answers accepted on the held-out questions, with two exceptions

- **Choice:** move on to the pilot phase. The owner set aside the second-machine check, and the judge rests on drafted labels.
- **Reason:** the measured targets are met on the Windows PC.
- **Evidence:** 44 held-out questions, 30 not reviewed. recall@10 34 of 35; faithfulness by the judge 32 of 35; correct refusal 9 of 9; judge agreement 0.94. The faithfulness margin is one answer and the judge passed at least one doubtful answer (q111), so treat that figure as unproven. Mac ids and embeddings not yet checked.

## 2026-12-30 · Judge calibrated on drafted labels, not a person's

- **Choice:** the owner accepted automatically drafted pass/fail labels in place of human ones for `gemma4:12b`, with no human pass planned.
- **Reason:** the sample documents are unfamiliar to the owner.
- **Evidence:** 50 answers, 49 drafted labels and 1 by a person. Agreement 0.94; altered numbers caught 12 of 12, real failures 4 of 7. This is one model agreeing with another: faithfulness scores are indicative and probably high. Calibrate again, with a person, on real documents.

## 2026-12-30 · Embedder stays Qwen3-Embedding-0.6B

- **Choice:** keep `Qwen/Qwen3-Embedding-0.6B`. BGE-M3 was close and stays the challenger.
- **Reason:** with reranking it put 2 more of 83 questions in the top 10 (3 won, 1 lost), under the 3 set beforehand as worth a rebuild. It did index twice as fast, which may justify another look before the corpus grows.
- **Evidence:** Windows PC, development split, same chunks and keyword vectors, 100 of the 150 golden questions not reviewed. recall@10 / recall@50 / MRR with reranking: Qwen 0.892 / 0.940 / 0.704, BGE-M3 0.916 / 0.964 / 0.712. Dense only: 0.892 / 0.940 / 0.611 and 0.904 / 1.000 / 0.670. Indexing 42.5 and 85.8 chunks/s, peak 1.7 and 1.9 GiB. Query on CPU plus search p50 0.16 s and 0.10 s.

## 2026-12-30 · Rerank 50 results, reading the title and section path

- **Choice:** Qwen3-Reranker-0.6B reads the top 50 hybrid results, each as title and section path followed by the text, and keeps 10. The title and section path are stored with every chunk.
- **Reason:** with the body alone, reranking put fewer answers in the top 10 than search without it. Reading 100 results instead of 50 nearly doubles the time for one more question.
- **Evidence:** Windows PC, 83 development questions (100 of the 150 golden questions not reviewed). recall@10 / MRR: hybrid 0.855 / 0.554; rerank 50, body only 0.831 / 0.634; rerank 50 0.892 / 0.704, p50 1.7 s; rerank 100 0.904 / 0.708, p50 3.2 s. Mac not measured.

## 2026-12-30 · Duplicates need the same text and the same access

- **Choice:** documents are aliases of one another only when tenant, content hash and access groups all match. Otherwise each is indexed.
- **Reason:** shared chunks never have to show one person the name or link of a document they may not see, and no access lists are merged.
- **Evidence:** registry tests. The sample corpus has no exact duplicates, so the extra index cost is unmeasured.

## 2026-12-30 · PyTorch 2.14 from the CUDA 13.0 index

- **Choice:** `torch` 2.14 and `torchvision` 0.29, from the cu130 index on Windows and from PyPI elsewhere.
- **Reason:** a matching pair exists there, and pinning the minor version keeps both machines on the same PyTorch.
- **Evidence:** on the Windows PC, CUDA is available and the embedder and reranker load. Mac not yet checked.

## 2026-12-30 · Qdrant 1.21.0

- **Choice:** server image `v1.21.0`; keep the Python client on the same minor version.
- **Reason:** latest stable release, with strict mode for rejecting reads without a tenant filter and per-prefetch scores for tracing. It builds HNSW with a new default method, which the older one can replace if retrieval quality drops.
- **Evidence:** server starts and reports ready. Retrieval quality not yet measured.

## 2026-12-30 · Documents stay on the machine

- **Choice:** `allow_hosted = false`. This settles the open question in the entry below.
- **Reason:** document text may not leave the PC.

## 2026-12-30 · Starting stack

- **Qdrant in Docker.** Dense, sparse and filtered search in one engine, int8 quantization, and the same API on a cluster later.
- **SQLite for registry and jobs.** One machine needs no broker. Moves to Postgres and a queue in phase 3.
- **Local models by default.** Whether documents may leave the PC is unanswered, so nothing is sent out.
- **Evidence:** hardware check and published benchmarks. Not yet measured on our own data.
