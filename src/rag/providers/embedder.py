"""Dense embeddings. Documents are embedded as they are; queries get the model's instruction prefix."""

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


class LocalEmbedder:
    def __init__(self, model: str, device: str):
        # Half precision on a GPU. On a CPU it is slower than full precision.
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = SentenceTransformer(model, device=device, model_kwargs={"dtype": dtype})
        cached = try_to_load_from_cache(model, "config.json")
        if not isinstance(cached, str):
            raise RuntimeError(f"Cannot tell which revision of {model} is loaded")
        self.name = f"{model}@{Path(cached).parent.name}"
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
