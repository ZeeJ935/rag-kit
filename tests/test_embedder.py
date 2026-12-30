"""The real embedding model."""

import pytest
import torch

from rag import config
from rag.providers.embedder import LocalEmbedder

TEXT = "Travel expenses are reimbursed within thirty days."


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(torch.tensor(a), torch.tensor(b), dim=0).item()


@pytest.mark.slow
def test_queries_get_the_instruction_and_documents_do_not():
    name = config.models()["embedder"]["name"]
    embedder = LocalEmbedder(name, "cpu")
    assert embedder.name.startswith(f"{name}@")
    plain = embedder.model.encode([TEXT], prompt="", normalize_embeddings=True)[0].tolist()
    assert cosine(embedder.embed_documents([TEXT])[0], plain) > 0.999
    assert cosine(embedder.embed_query(TEXT), plain) < 0.999
    assert len(plain) == embedder.dimensions == 1024

    if torch.cuda.is_available() or torch.backends.mps.is_available():
        gpu = LocalEmbedder(name, "cuda" if torch.cuda.is_available() else "mps")
        assert cosine(gpu.embed_documents([TEXT])[0], embedder.embed_documents([TEXT])[0]) > 0.999
