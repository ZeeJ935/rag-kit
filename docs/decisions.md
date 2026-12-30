# Decisions

Newest first. Record only choices that are costly to reverse.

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
