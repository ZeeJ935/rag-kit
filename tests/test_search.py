"""The three search modes and their access filter."""

import pytest
from test_upsert import FakeEmbedder, pipe  # noqa: F401

from rag.query.search import MODES, Searcher


class QueryEmbedder(FakeEmbedder):
    def embed_query(self, text):
        return self.embed_documents([text])[0]


@pytest.fixture
def searcher(pipe):  # noqa: F811
    pipe.put("open.md", "Travel expenses are reimbursed.")
    pipe.put("secret.md", "Travel expenses for directors are unlimited.")
    pipe.registry.upsert_document(
        "s/secret.md", tenant="default", source="s",
        content_hash=pipe.registry.document("s/secret.md")["content_hash"], acl_groups=["hr"],
    )  # fmt: skip
    pipe.run()
    return Searcher(pipe.client, QueryEmbedder(), alias=pipe.alias)


def found(searcher, mode, **who):
    who = {"tenant": "default", "groups": ["all"], **who}
    return {hit.doc_id for hit in searcher.search("travel expenses", mode=mode, **who)}


@pytest.mark.slow
@pytest.mark.parametrize("mode", MODES)
def test_every_mode_returns_only_what_the_user_may_see(searcher, mode):
    assert found(searcher, mode) == {"s/open.md"}
    assert found(searcher, mode, groups=["all", "hr"]) == {"s/open.md", "s/secret.md"}
    assert found(searcher, mode, tenant="other") == set()
    assert found(searcher, mode, groups=[]) == set()


@pytest.mark.slow
def test_a_hit_carries_the_title_it_was_indexed_with(searcher):
    hit = searcher.search("travel expenses", tenant="default", groups=["all"])[0]
    assert hit.header == "open.md"
    assert hit.full_text == f"open.md\n\n{hit.text}"


@pytest.mark.slow
def test_a_query_from_another_embedding_model_is_refused(searcher):
    with pytest.raises(RuntimeError, match="embedding_model"):
        Searcher(searcher.client, QueryEmbedder("fake@2"), alias=searcher.alias)
