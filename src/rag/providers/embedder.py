"""Dense embeddings. Documents are embedded as they are; queries get the model's instruction prefix."""

import gc
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import torch
from huggingface_hub import try_to_load_from_cache
from sentence_transformers import SentenceTransformer

BATCH = 32


class Embedder(Protocol):
    name: str  # model and revision; vectors from different names must never be compared
    dimensions: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


def cached_revision(model: str) -> str:
    cached = try_to_load_from_cache(model, "config.json")
    if not isinstance(cached, str):
        raise RuntimeError(f"Cannot tell which revision of {model} is downloaded")
    return Path(cached).parent.name


class LocalEmbedder:
    def __init__(self, model: str, device: str):
        # Half precision on a GPU. On a CPU it is slower than full precision.
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = SentenceTransformer(model, device=device, model_kwargs={"dtype": dtype})
        self.name = f"{model}@{cached_revision(model)}"
        self.dimensions = self.model.get_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        batch = BATCH
        while True:
            try:
                return self.model.encode_document(texts, batch_size=batch, normalize_embeddings=True).tolist()
            except torch.OutOfMemoryError:
                if batch == 1:
                    raise
                batch //= 2
                torch.cuda.empty_cache()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode_query([text], normalize_embeddings=True)[0].tolist()


class LazyEmbedder:
    """Takes the GPU only when there is text to embed, and can give it back.

    Its name is known without loading, so deletes and access changes never wait for the model.
    """

    def __init__(
        self,
        model: str,
        device: str,
        dimensions: int,
        *,
        revision: str | None = None,
        before_load: Callable[[], None] = lambda: None,
        load: Callable = LocalEmbedder,
    ):
        self.model_name, self.device, self.dimensions = model, device, dimensions
        self.name = f"{model}@{revision or cached_revision(model)}"
        self.before_load, self.load, self.loaded = before_load, load, None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.loaded is None:
            self.before_load()
            self.loaded = self.load(self.model_name, self.device)
        return self.loaded.embed_documents(texts)

    def release(self) -> None:
        if self.loaded is not None:
            self.loaded = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
