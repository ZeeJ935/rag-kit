"""Work through the registry's jobs: embed chunks and keep the Qdrant collection in step.

Run: uv run python -m rag.ingest.upsert

A job is completed only after Qdrant has confirmed the write. The collection is reached by readers
through the alias, and records which embedding model and chunking built it.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

from ollama import Client as Ollama
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from rag import config
from rag.ingest.chunk import load_chunks
from rag.ingest.clean import content_hash
from rag.ingest.extract import load_parsed, parsed_path, read_metadata
from rag.providers.embedder import Embedder, LocalEmbedder
from rag.registry import Job, Registry

ALIAS = "docs_current"
# Average keywords per chunk in the sample corpus. It must be the same when indexing and searching.
BM25 = models.Bm25Config(avg_len=112).model_dump(exclude_none=True)
EMBED_AHEAD = 512  # chunks gathered across documents before embedding
POINT_BATCH = 256
RETRY_SECONDS = 600
NOT_READY_SECONDS = 60


class NotReady(Exception):
    """An earlier stage has not caught up yet. That is not the document's fault."""


@dataclass
class Report:
    indexed: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    access: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


def bm25(text: str) -> models.Document:
    """Qdrant turns the text into a keyword vector itself."""
    return models.Document(text=text, model="qdrant/bm25", options=BM25)


def collection_name(model: str, chunking_version: int) -> str:
    return f"docs_c{chunking_version}_{model.split('@')[0].split('/')[-1].lower()}"


def ensure_collection(
    client: QdrantClient, name: str, embedder: Embedder, chunking_version: int, alias: str = ALIAS
) -> None:
    """Create the collection and its indexes, or check that it was built the same way."""
    built = {"embedding_model": embedder.name, "chunking_version": chunking_version}
    if client.collection_exists(name):
        stored = client.get_collection(name).config.metadata or {}
        for key, value in built.items():
            if stored.get(key) != value:
                raise RuntimeError(
                    f"{name} was built with {key} {stored.get(key)}, not {value}. Use a new collection."
                )
    else:
        client.create_collection(
            name,
            vectors_config={
                "dense": models.VectorParams(
                    size=embedder.dimensions, distance=models.Distance.COSINE, on_disk=True
                )
            },
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
            ),
            metadata=built,
        )
        # Before any data, so filtered searches are indexed from the start.
        indexes = {
            "tenant": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
            "acl_groups": models.PayloadSchemaType.KEYWORD,
            "doc_id": models.PayloadSchemaType.KEYWORD,
            "source": models.PayloadSchemaType.KEYWORD,
            "chunk_index": models.PayloadSchemaType.INTEGER,
        }
        for key, schema in indexes.items():
            client.create_payload_index(name, key, schema, wait=True)

    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    if alias not in aliases:
        client.update_collection_aliases(
            [
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(collection_name=name, alias_name=alias)
                )
            ]
        )
    elif aliases[alias] != name:
        # Switching is a separate step, taken only after the new collection has been evaluated.
        raise RuntimeError(f"Alias {alias} points to {aliases[alias]}, not {name}")


def of_document(doc_id: str, from_index: int | None = None) -> models.Filter:
    must = [models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
    if from_index is not None:
        must.append(models.FieldCondition(key="chunk_index", range=models.Range(gte=from_index)))
    return models.Filter(must=must)


def prepare(registry: Registry, job: Job, cleaned: Path, chunked: Path) -> list:
    """The chunks for an index job, after checking that every stage saw the same text."""
    if not (parsed_path(cleaned, job.doc_id).exists() and parsed_path(chunked, job.doc_id).exists()):
        raise NotReady("not cleaned and chunked yet")
    clean_stamp = read_metadata(parsed_path(cleaned, job.doc_id))["stamp"]
    if content_hash(load_parsed(cleaned, job.doc_id)) != job.content_hash:
        raise NotReady("the registry and the cleaned file disagree")
    if not read_metadata(parsed_path(chunked, job.doc_id))["stamp"].endswith(f":{clean_stamp}"):
        raise NotReady("the chunks are stale")
    return load_chunks(chunked, job.doc_id)


def write(client, collection, registry, job, chunks, vectors, model, chunking_version) -> None:
    document = registry.document(job.doc_id)
    shared = {
        "doc_id": job.doc_id,
        "content_hash": job.content_hash,
        "tenant": document["tenant"],
        "acl_groups": registry.acl_groups(job.doc_id),
        "source": document["source"],
        "embedding_model": model,
        "chunking_version": chunking_version,
    }
    points = [
        models.PointStruct(
            id=c.chunk_id,
            vector={"dense": vector, "bm25": bm25(c.embed_text)},
            payload={
                **shared,
                "chunk_index": c.chunk_index,
                "parent_id": c.parent_id,
                "section_path": c.section_path,
                # Title and section path, as indexed in front of the text.
                "header": c.embed_text.removesuffix(c.text).rstrip(),
                "text": c.text,
                "page": c.page,
                "page_end": c.page_end,
            },
        )
        for c, vector in zip(chunks, vectors, strict=True)
    ]
    for start in range(0, len(points), POINT_BATCH):
        client.upsert(collection, points[start : start + POINT_BATCH], wait=True)
    # A shorter document leaves chunks behind at the end.
    client.delete(collection, models.FilterSelector(filter=of_document(job.doc_id, len(chunks))), wait=True)


def run_jobs(
    registry: Registry,
    client: QdrantClient,
    collection: str,
    embedder: Embedder,
    cleaned: Path,
    chunked: Path,
    *,
    chunking_version: int,
    show=lambda _: None,
) -> Report:
    report = Report()
    held: dict[int, Job] = {}
    waiting: list[tuple[Job, list]] = []

    def done(job: Job, **result) -> None:
        registry.complete(job, **result)
        del held[job.job_id]

    def failed(job: Job, error: Exception) -> None:
        report.failed[job.doc_id] = f"{type(error).__name__}: {error}"
        registry.fail(job, report.failed[job.doc_id], retry_after=RETRY_SECONDS)
        del held[job.job_id]

    def index_waiting() -> None:
        try:
            vectors = embedder.embed_documents([c.embed_text for _, chunks in waiting for c in chunks])
        except Exception as error:
            if len(waiting) == 1:
                failed(waiting[0][0], error)
                waiting.clear()
                return
            vectors = None  # find the bad document by embedding one at a time
        start = 0
        for job, chunks in waiting:
            try:
                if vectors is None:
                    own = embedder.embed_documents([c.embed_text for c in chunks])
                else:
                    own = vectors[start : start + len(chunks)]
                    start += len(chunks)
                write(client, collection, registry, job, chunks, own, embedder.name, chunking_version)
                done(job, chunk_count=len(chunks), chunking_version=chunking_version,
                     embedding_model=embedder.name)  # fmt: skip
                report.indexed.append(job.doc_id)
            except ResponseHandlingException:
                raise  # Qdrant is unreachable, which is not the document's fault
            except Exception as error:
                failed(job, error)
        waiting.clear()
        show(f"{len(report.indexed)} documents indexed")

    try:
        while True:
            job = registry.claim()
            if job is None:
                if not waiting:
                    return report
                index_waiting()
                continue
            held[job.job_id] = job
            try:
                if job.kind == "delete":
                    client.delete(
                        collection, models.FilterSelector(filter=of_document(job.doc_id)), wait=True
                    )
                    done(job)
                    report.deleted.append(job.doc_id)
                elif job.kind == "acl":
                    groups = {"acl_groups": registry.acl_groups(job.doc_id)}
                    client.set_payload(collection, groups, points=of_document(job.doc_id), wait=True)
                    done(job)
                    report.access.append(job.doc_id)
                else:
                    # A job that has been tried before may be what killed the worker. It goes alone,
                    # so that another crash is not counted against documents that were beside it.
                    alone = job.attempts > 1
                    if alone and waiting:
                        index_waiting()
                    waiting.append((job, prepare(registry, job, cleaned, chunked)))
                    if alone or sum(len(chunks) for _, chunks in waiting) >= EMBED_AHEAD:
                        index_waiting()
            except ResponseHandlingException:
                raise
            except NotReady:
                registry.release(job, retry_after=NOT_READY_SECONDS)
                del held[job.job_id]
            except Exception as error:
                failed(job, error)
    finally:
        # Interrupted or unreachable: hand back what was not finished.
        for job in held.values():
            registry.release(job)


def unload_llm() -> None:
    """The embedder needs the GPU to itself."""
    client = Ollama(host=config.service_url("OLLAMA_URL", 11434))
    try:
        for model in client.ps().models:
            client.generate(model=model.model, keep_alive=0)
    except ConnectionError:
        pass  # Ollama is not running, so nothing is loaded


def main() -> None:
    from rag.ingest.worker import single_worker  # imported here: the worker imports this module

    with single_worker(config.ROOT / "data" / "worker.lock"):
        index_all()


def index_all() -> None:
    profile, settings = config.profile(), config.models()
    version = settings["chunking"]["version"]
    if profile["ingest_device"] != "cpu":
        unload_llm()
    embedder = LocalEmbedder(settings["embedder"]["name"], profile["ingest_device"])
    client = QdrantClient(config.service_url("QDRANT_URL", 6333), timeout=120)
    collection = collection_name(embedder.name, version)
    ensure_collection(client, collection, embedder, version)
    data = config.ROOT / "data"
    with Registry(data / "registry.db") as registry:
        report = run_jobs(
            registry, client, collection, embedder, data / "clean", data / "chunks",
            chunking_version=version, show=print,
        )  # fmt: skip
        expected = registry.indexed_chunk_count()
        jobs = registry.job_counts()
    found = client.count(collection, exact=True).count
    print(f"{len(report.indexed)} indexed, {len(report.deleted)} deleted, "
          f"{len(report.access)} access updates, {len(report.failed)} failed")  # fmt: skip
    print(f"jobs: {jobs}")
    print(f"{collection}: {found} points, registry expects {expected}")
    for doc_id, error in report.failed.items():
        print(f"  {ascii(doc_id)}: {ascii(error)}")
    sys.exit(0 if found == expected and not report.failed else 1)


if __name__ == "__main__":
    main()
