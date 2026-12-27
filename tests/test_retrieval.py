
import pytest

from app.rag import vector_store


TEST_USER_ID = "00000000-0000-4000-8000-000000000001"


class FakeVectors(list):
    def tolist(self):
        return list(self)


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        return FakeVectors(
            [[0.1, 0.2] for _ in texts]
        )


class FakeCollection:
    def __init__(self, result):
        self.result = result
        self.last_query = None

    def query(self, **kwargs):
        self.last_query = kwargs
        return self.result


def setup_retrieval(monkeypatch, result):
    collection = FakeCollection(result)

    monkeypatch.setattr(
        vector_store,
        "_embedder",
        FakeEmbedder(),
    )

    monkeypatch.setattr(
        vector_store,
        "_collection",
        collection,
    )

    return collection


def make_metadata(**extra):
    return {
        "filename": "notes.txt",
        "user_id": TEST_USER_ID,
        **extra,
    }


def test_retrieval_returns_multiple_chunks(monkeypatch):
    collection = setup_retrieval(
        monkeypatch,
        {
            "ids": [["chunk_1", "chunk_2"]],
            "documents": [[
                "Python is popular.",
                "Python supports AI.",
            ]],
            "metadatas": [[
                make_metadata(page=1),
                make_metadata(page=2),
            ]],
            "distances": [[0.1, 0.2]],
        },
    )

    results = vector_store.search_chunks(
        "Tell me about Python",
        top_k=2,
        user_id=TEST_USER_ID,
    )

    assert len(results) == 2

    assert results[0]["id"] == "chunk_1"
    assert results[1]["id"] == "chunk_2"

    assert results[0]["text"] == "Python is popular."
    assert results[1]["text"] == "Python supports AI."

    assert results[0]["metadata"]["page"] == 1
    assert results[1]["metadata"]["page"] == 2

    assert results[0]["distance"] == 0.1
    assert results[1]["distance"] == 0.2

    assert collection.last_query["where"] == {
        "user_id": TEST_USER_ID
    }


def test_retrieval_respects_top_k(monkeypatch):
    collection = setup_retrieval(
        monkeypatch,
        {
            "ids": [["chunk_1"]],
            "documents": [["Relevant information."]],
            "metadatas": [[make_metadata()]],
            "distances": [[0.15]],
        },
    )

    vector_store.search_chunks(
        "What is relevant?",
        top_k=7,
        user_id=TEST_USER_ID,
    )

    assert collection.last_query["n_results"] == 7


def test_retrieval_handles_no_results(monkeypatch):
    setup_retrieval(
        monkeypatch,
        {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        },
    )

    results = vector_store.search_chunks(
        "Unknown topic",
        user_id=TEST_USER_ID,
    )

    assert results == []


def test_retrieval_rejects_missing_metadata(monkeypatch):
    setup_retrieval(
        monkeypatch,
        {
            "ids": [["chunk_1"]],
            "documents": [["Some document text."]],
            "metadatas": [[None]],
            "distances": [[0.25]],
        },
    )

    with pytest.raises(
        ValueError,
        match="ownership is inconsistent",
    ):
        vector_store.search_chunks(
            "Find document",
            user_id=TEST_USER_ID,
        )


def test_retrieval_handles_missing_distance(monkeypatch):
    setup_retrieval(
        monkeypatch,
        {
            "ids": [["chunk_1"]],
            "documents": [["Some document text."]],
            "metadatas": [[make_metadata()]],
            "distances": [[None]],
        },
    )

    results = vector_store.search_chunks(
        "Find document",
        user_id=TEST_USER_ID,
    )

    assert len(results) == 1
    assert results[0]["id"] == "chunk_1"
    assert results[0]["distance"] is None


def test_retrieval_rejects_missing_chunk_ids(monkeypatch):
    setup_retrieval(
        monkeypatch,
        {
            "documents": [["Some document text."]],
            "metadatas": [[make_metadata()]],
            "distances": [[0.25]],
        },
    )

    with pytest.raises(
        ValueError,
        match="Retrieved chunk IDs are incomplete",
    ):
        vector_store.search_chunks(
            "Find document",
            user_id=TEST_USER_ID,
        )


def test_retrieval_rejects_another_users_chunk(monkeypatch):
    setup_retrieval(
        monkeypatch,
        {
            "ids": [["chunk_1"]],
            "documents": [["Private document text."]],
            "metadatas": [[
                {
                    "filename": "private.txt",
                    "user_id": "00000000-0000-4000-8000-000000000002",
                }
            ]],
            "distances": [[0.1]],
        },
    )

    with pytest.raises(
        ValueError,
        match="ownership is inconsistent",
    ):
        vector_store.search_chunks(
            "Find document",
            user_id=TEST_USER_ID,
        )


def test_retrieval_rejects_empty_question(monkeypatch):
    setup_retrieval(monkeypatch, {})

    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        vector_store.search_chunks(
            "",
            user_id=TEST_USER_ID,
        )


def test_retrieval_rejects_zero_top_k(monkeypatch):
    setup_retrieval(monkeypatch, {})

    with pytest.raises(
        ValueError,
        match="positive integer",
    ):
        vector_store.search_chunks(
            "Python",
            top_k=0,
            user_id=TEST_USER_ID,
        )


def test_retrieval_rejects_negative_top_k(monkeypatch):
    setup_retrieval(monkeypatch, {})

    with pytest.raises(
        ValueError,
        match="positive integer",
    ):
        vector_store.search_chunks(
            "Python",
            top_k=-1,
            user_id=TEST_USER_ID,
        )
