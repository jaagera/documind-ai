
from types import SimpleNamespace

import pytest

from app.rag import vector_store


TEST_USER_ID = "00000000-0000-4000-8000-000000000001"


# --------------------------------------------------
# TEST DOUBLES
# --------------------------------------------------

class FakeEmbedder:
    """Simulates an encode-compatible embedding provider."""

    def encode(self, texts, normalize_embeddings=True):
        assert normalize_embeddings is True
        return FakeVectors([[0.1, 0.2] for _ in texts])


class FakeVectors(list):
    def tolist(self):
        return list(self)


class FakeCollection:
    """Simulates the ChromaDB collection."""

    def __init__(self):
        self.added_data = {}
        self.query_data = {}
        self.deleted_filter = None
        self.total_chunks = 5

    def add(self, **kwargs):
        self.added_data = kwargs

    def query(self, **kwargs):
        self.query_data = kwargs
        return {
            "ids": [["chunk-1"]],
            "documents": [["Python is useful."]],
            "metadatas": [[
                {
                    "filename": "sample.txt",
                    "page": 0,
                    "user_id": TEST_USER_ID,
                }
            ]],
            "distances": [[0.15]],
        }

    def delete(self, where):
        self.deleted_filter = where

    def count(self):
        return self.total_chunks


class FakeGeminiModels:
    """Simulates Gemini's embedding API."""

    def __init__(self, response_factory=None):
        self.calls = []
        self.response_factory = response_factory

    def embed_content(self, **kwargs):
        self.calls.append(kwargs)

        if self.response_factory:
            return self.response_factory(kwargs)

        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.1, 0.2, 0.3])
                for _ in kwargs["contents"]
            ]
        )


class FakeGeminiClient:
    def __init__(self, response_factory=None):
        self.models = FakeGeminiModels(response_factory)


# --------------------------------------------------
# EXISTING VECTOR STORE TESTS
# --------------------------------------------------

def test_add_chunks_stores_embeddings(monkeypatch):
    embedder = FakeEmbedder()
    collection = FakeCollection()

    monkeypatch.setattr(vector_store, "_embedder", embedder)
    monkeypatch.setattr(vector_store, "_collection", collection)

    vector_store.add_chunks(
        ["Python is useful."],
        [{"filename": "sample.txt"}],
        ["chunk-1"],
        user_id=TEST_USER_ID,
    )

    assert collection.added_data["documents"] == [
        "Python is useful."
    ]
    assert collection.added_data["ids"] == ["chunk-1"]
    assert collection.added_data["embeddings"] == [[0.1, 0.2]]
    assert collection.added_data["metadatas"][0]["user_id"] == TEST_USER_ID


def test_add_empty_chunks_does_nothing(monkeypatch):
    collection = FakeCollection()

    monkeypatch.setattr(vector_store, "_collection", collection)

    vector_store.add_chunks(
        [],
        [],
        [],
        user_id=TEST_USER_ID,
    )

    assert collection.added_data == {}


def test_search_chunks_returns_matches(monkeypatch):
    embedder = FakeEmbedder()
    collection = FakeCollection()

    monkeypatch.setattr(vector_store, "_embedder", embedder)
    monkeypatch.setattr(vector_store, "_collection", collection)

    results = vector_store.search_chunks(
        "What is Python?",
        top_k=3,
        user_id=TEST_USER_ID,
    )

    assert len(results) == 1
    assert results[0]["text"] == "Python is useful."
    assert results[0]["metadata"]["filename"] == "sample.txt"
    assert results[0]["distance"] == 0.15
    assert collection.query_data["n_results"] == 3
    assert collection.query_data["where"] == {
        "user_id": TEST_USER_ID
    }


def test_delete_document_chunks(monkeypatch):
    collection = FakeCollection()

    monkeypatch.setattr(vector_store, "_collection", collection)

    vector_store.delete_document_chunks(
        "document-123",
        user_id=TEST_USER_ID,
    )

    assert collection.deleted_filter == {
        "$and": [
            {"document_id": "document-123"},
            {"user_id": TEST_USER_ID},
        ]
    }


def test_count_chunks(monkeypatch):
    collection = FakeCollection()
    collection.total_chunks = 12

    monkeypatch.setattr(vector_store, "_collection", collection)

    assert vector_store.count_chunks() == 12


# --------------------------------------------------
# GEMINI EMBEDDING TESTS
# --------------------------------------------------

def configure_gemini(monkeypatch, client):
    monkeypatch.setattr(
        vector_store,
        "_get_gemini_client",
        lambda: client,
    )

    monkeypatch.setattr(
        vector_store,
        "GEMINI_EMBEDDING_DIMENSIONS",
        3,
    )

    monkeypatch.setattr(
        vector_store,
        "GEMINI_EMBEDDING_MODEL",
        "gemini-embedding-001",
    )


def test_gemini_embedding_generates_vectors(monkeypatch):
    client = FakeGeminiClient()
    configure_gemini(monkeypatch, client)

    embedder = vector_store.GeminiEmbedder()

    result = embedder.encode(
        ["Python is useful."],
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert result == [[0.1, 0.2, 0.3]]
    assert len(client.models.calls) == 1

    call = client.models.calls[0]

    assert call["model"] == "gemini-embedding-001"
    assert call["contents"] == ["Python is useful."]
    assert call["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert call["config"].output_dimensionality == 3


def test_gemini_embedding_batches_texts(monkeypatch):
    client = FakeGeminiClient()
    configure_gemini(monkeypatch, client)

    monkeypatch.setattr(
        vector_store,
        "EMBEDDING_BATCH_SIZE",
        2,
    )

    embedder = vector_store.GeminiEmbedder()

    result = embedder.encode(
        ["one", "two", "three", "four", "five"]
    )

    assert len(result) == 5
    assert len(client.models.calls) == 3

    assert client.models.calls[0]["contents"] == ["one", "two"]
    assert client.models.calls[1]["contents"] == ["three", "four"]
    assert client.models.calls[2]["contents"] == ["five"]


def test_gemini_embedding_empty_input_does_not_call_api(monkeypatch):
    client = FakeGeminiClient()
    configure_gemini(monkeypatch, client)

    embedder = vector_store.GeminiEmbedder()

    assert embedder.encode([]) == []
    assert client.models.calls == []


def test_gemini_embedding_rejects_wrong_embedding_count(monkeypatch):
    def wrong_response(kwargs):
        return SimpleNamespace(embeddings=[])

    client = FakeGeminiClient(wrong_response)
    configure_gemini(monkeypatch, client)

    embedder = vector_store.GeminiEmbedder()

    with pytest.raises(RuntimeError, match="unexpected"):
        embedder.encode(["Python"])


def test_gemini_embedding_rejects_wrong_dimensions(monkeypatch):
    def wrong_response(kwargs):
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.1, 0.2])
            ]
        )

    client = FakeGeminiClient(wrong_response)
    configure_gemini(monkeypatch, client)

    embedder = vector_store.GeminiEmbedder()

    with pytest.raises(RuntimeError, match="dimension"):
        embedder.encode(["Python"])


def test_gemini_embedding_rejects_missing_values(monkeypatch):
    def wrong_response(kwargs):
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=None)]
        )

    client = FakeGeminiClient(wrong_response)
    configure_gemini(monkeypatch, client)

    embedder = vector_store.GeminiEmbedder()

    with pytest.raises(RuntimeError, match="empty embedding"):
        embedder.encode(["Python"])


def test_gemini_query_uses_retrieval_query_task(monkeypatch):
    client = FakeGeminiClient()
    configure_gemini(monkeypatch, client)

    monkeypatch.setattr(
        vector_store,
        "_embedder",
        vector_store.GeminiEmbedder(),
    )

    vector_store._embed_texts(
        ["What is Python?"],
        task_type="RETRIEVAL_QUERY",
    )

    assert (
        client.models.calls[0]["config"].task_type
        == "RETRIEVAL_QUERY"
    )


def test_missing_gemini_api_key_raises_error(monkeypatch):
    monkeypatch.setattr(vector_store, "_gemini_client", None)
    monkeypatch.setattr(vector_store, "GEMINI_API_KEY", "")

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        vector_store._get_gemini_client()
