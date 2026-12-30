"""Shared test setup."""

import pytest

from rag import config


def pytest_configure(config):
    config.addinivalue_line("markers", "ollama: loads a model in Ollama")


def pytest_collection_modifyitems(items):
    # Loading a model in Ollama can fail with a CUDA error (RTX 3060, driver 621.24), most often
    # when an earlier test has put one on the GPU. These tests go first, which helps but does not
    # prevent it.
    items.sort(key=lambda item: item.get_closest_marker("ollama") is None)


@pytest.fixture
def ollama_models():
    """Hands the GPU back afterwards."""
    from ollama import Client

    yield
    client = Client(host=config.service_url("OLLAMA_URL", 11434))
    for model in client.ps().models:
        client.generate(model=model.model, keep_alive=0)
