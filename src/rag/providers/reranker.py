"""Reranking: a model reads the question and one passage together and scores the match."""

from pathlib import Path
from typing import Protocol

import torch
from huggingface_hub import try_to_load_from_cache
from sentence_transformers import CrossEncoder

BATCH = 16


class Reranker(Protocol):
    name: str  # model and revision; a score threshold holds only for the name it was chosen with

    def score(self, question: str, texts: list[str]) -> list[float]: ...


class LocalReranker:
    def __init__(self, model: str, device: str):
        # Half precision on a GPU. On a CPU it is slower than full precision.
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = CrossEncoder(model, device=device, model_kwargs={"dtype": dtype})
        cached = try_to_load_from_cache(model, "config.json")
        if not isinstance(cached, str):
            raise RuntimeError(f"Cannot tell which revision of {model} is loaded")
        self.name = f"{model}@{Path(cached).parent.name}"

    def score(self, question: str, texts: list[str]) -> list[float]:
        pairs = [(question, text) for text in texts]
        batch = BATCH
        while True:
            try:
                return self.model.predict(pairs, batch_size=batch, show_progress_bar=False).tolist()
            except torch.OutOfMemoryError:
                if batch == 1:
                    raise
                batch //= 2
                torch.cuda.empty_cache()
