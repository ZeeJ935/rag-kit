"""Backup and restore of the registry, the search index and the settings beside them."""

import uuid

import pytest
from test_search import QueryEmbedder
from test_upsert import URL, pipe  # noqa: F401

from rag.backup import back_up, restore
from rag.query.search import Searcher
from rag.registry import Registry


@pytest.fixture
def backed_up(pipe, tmp_path):  # noqa: F811
    pipe.put("open.md", "Travel expenses are reimbursed.")
    pipe.put("secret.md", "Travel expenses for directors are unlimited.")
    pipe.registry.upsert_document(
        "s/secret.md", tenant="default", source="s",
        content_hash=pipe.registry.document("s/secret.md")["content_hash"], acl_groups=["hr"],
    )  # fmt: skip
    pipe.run()
    data = tmp_path / "data"
    data.mkdir()
    (data / "access.toml").write_text('"s/secret" = ["hr"]\n', encoding="utf-8")
    folder = back_up(
        tmp_path / "backup", data, pipe.client, URL, alias=pipe.alias, registry=tmp_path / "r.db"
    )
    return pipe, folder


@pytest.fixture
def restored_names(pipe):  # noqa: F811
    name = f"test_{uuid.uuid4().hex}"
    yield name, f"{name}_alias"
    pipe.client.delete_collection(name)


@pytest.mark.slow
def test_a_restored_copy_holds_the_same_index_registry_and_access(backed_up, restored_names, tmp_path):
    pipe, folder = backed_up  # noqa: F811
    collection, alias = restored_names
    target = tmp_path / "restored"
    restore(folder, target, pipe.client, URL, collection=collection, alias=alias)

    original = Searcher(pipe.client, QueryEmbedder(), alias=pipe.alias)
    copy = Searcher(pipe.client, QueryEmbedder(), alias=alias)  # also checks the embedding model
    for groups in (["all"], ["all", "hr"]):
        who = {"tenant": "default", "groups": groups}
        # Equal scores come back in no fixed order, so compare what was found and how it scored.
        found = [
            sorted((h.score, h.chunk_id) for h in searcher.search("travel expenses", **who))
            for searcher in (original, copy)
        ]
        assert found[0] == found[1] and found[0]
    with Registry(target / "registry.db") as registry:
        assert registry.live_documents() == pipe.registry.live_documents()
        assert registry.acl_groups("s/secret.md") == ["hr"]
        assert registry.indexed_chunk_count() == pipe.client.count(alias, exact=True).count
    assert (target / "access.toml").read_bytes() == (tmp_path / "data" / "access.toml").read_bytes()
    assert pipe.client.list_snapshots(pipe.collection) == []  # nothing left on the server


@pytest.mark.slow
def test_restore_never_overwrites_and_refuses_a_damaged_backup(backed_up, restored_names, tmp_path):
    pipe, folder = backed_up  # noqa: F811
    collection, alias = restored_names
    target = tmp_path / "restored"
    with pytest.raises(RuntimeError, match="already"):
        restore(folder, target, pipe.client, URL)  # the collection is still there
    target.mkdir()
    (target / "registry.db").write_bytes(b"in use")
    with pytest.raises(RuntimeError, match="already"):
        restore(folder, target, pipe.client, URL, collection=collection, alias=alias)
    assert (target / "registry.db").read_bytes() == b"in use"
    (folder / "access.toml").write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="damaged"):
        restore(folder, tmp_path / "other", pipe.client, URL, collection=collection, alias=alias)
    assert not pipe.client.collection_exists(collection)
