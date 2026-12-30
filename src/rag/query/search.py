"""Dense, keyword and hybrid search. The tenant and access filter is part of every query."""

from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from rag.ingest.upsert import ALIAS, bm25

MODES = ("dense", "bm25", "hybrid")
CANDIDATES = 100  # from each side of a hybrid search


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    section_path: list[str]
    page: int | None
    score: float
    header: str = ""  # title and section path
    content_hash: str = ""  # which version of the document this came from

    @property
    def full_text(self) -> str:
        """The text as it was indexed."""
        return f"{self.header}\n\n{self.text}" if self.header else self.text


class Searcher:
    def __init__(self, client: QdrantClient, embedder, alias: str = ALIAS):
        self.client, self.embedder, self.alias = client, embedder, alias
        target = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}.get(alias)
        if target is None:
            raise RuntimeError(f"There is no collection behind {alias}; run rag.ingest.upsert")
        self.collection = target
        built = (client.get_collection(target).config.metadata or {}).get("embedding_model")
        if built != embedder.name:
            raise RuntimeError(f"{target} has embedding_model {built}, but queries would use {embedder.name}")

    def search(
        self, question: str, *, tenant: str, groups: list[str], mode: str = "hybrid", limit: int = 50
    ) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        if not groups:
            return []  # someone with no groups may see nothing
        allowed = models.Filter(
            must=[
                models.FieldCondition(key="tenant", match=models.MatchValue(value=tenant)),
                models.FieldCondition(key="acl_groups", match=models.MatchAny(any=list(groups))),
            ]
        )
        # The full vectors on disk re-score what the int8 copies in RAM find.
        exact = models.SearchParams(quantization=models.QuantizationSearchParams(rescore=True))
        sides = {}
        if mode != "bm25":
            sides["dense"] = {"query": self.embedder.embed_query(question), "using": "dense", "params": exact}
        if mode != "dense":
            sides["bm25"] = {"query": bm25(question), "using": "bm25"}

        if mode == "hybrid":
            response = self.client.query_points(
                self.alias,
                prefetch=[
                    models.Prefetch(**side, filter=allowed, limit=CANDIDATES) for side in sides.values()
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=allowed,
                limit=limit,
            )
        else:
            side = sides[mode]
            response = self.client.query_points(
                self.alias,
                query=side["query"],
                using=side["using"],
                search_params=side.get("params"),
                query_filter=allowed,
                limit=limit,
            )
        return [
            Hit(
                chunk_id=str(point.id),
                doc_id=point.payload["doc_id"],
                text=point.payload["text"],
                section_path=point.payload["section_path"],
                page=point.payload["page"],
                score=point.score,
                header=point.payload["header"],
                content_hash=point.payload["content_hash"],
            )
            for point in response.points
        ]
