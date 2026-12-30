"""The package installs and imports."""


def test_import():
    import rag

    assert rag.__doc__


def test_services_are_not_reached_through_localhost(monkeypatch):
    from rag import config

    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    assert config.service_url("QDRANT_URL", 6333) == "http://127.0.0.1:6333"
