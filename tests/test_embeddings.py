
from app.rag import vector_store


class FakeEmbedder:
    """Simulates the SentenceTransformer model."""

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
            "documents": [["Python is useful."]],
            "metadatas": [[{"filename": "sample.txt", "page": 0}]],
            "distances": [[0.15]],
        }

    def delete(self, where):
        self.deleted_filter = where

    def count(self):
        return self.total_chunks


def test_add_chunks_stores_embeddings(monkeypatch):
    embedder = FakeEmbedder()
    collection = FakeCollection()

    monkeypatch.setattr(vector_store, "_embedder", embedder)
    monkeypatch.setattr(vector_store, "_collection", collection)

    vector_store.add_chunks(
        ["Python is useful."],
        [{"filename": "sample.txt"}],
        ["chunk-1"],
    )

    assert collection.added_data["documents"] == ["Python is useful."]
    assert collection.added_data["ids"] == ["chunk-1"]
    assert collection.added_data["embeddings"] == [[0.1, 0.2]]


def test_add_empty_chunks_does_nothing(monkeypatch):
    collection = FakeCollection()

    monkeypatch.setattr(vector_store, "_collection", collection)

    vector_store.add_chunks([], [], [])

    assert collection.added_data == {}


def test_search_chunks_returns_matches(monkeypatch):
    embedder = FakeEmbedder()
    collection = FakeCollection()

    monkeypatch.setattr(vector_store, "_embedder", embedder)
    monkeypatch.setattr(vector_store, "_collection", collection)

    results = vector_store.search_chunks("What is Python?", top_k=3)

    assert len(results) == 1
    assert results[0]["text"] == "Python is useful."
    assert results[0]["metadata"]["filename"] == "sample.txt"
    assert results[0]["distance"] == 0.15
    assert collection.query_data["n_results"] == 3


def test_delete_document_chunks(monkeypatch):
    collection = FakeCollection()

    monkeypatch.setattr(vector_store, "_collection", collection)

    vector_store.delete_document_chunks("document-123")

    assert collection.deleted_filter == {
        "document_id": "document-123"
    }


def test_count_chunks(monkeypatch):
    collection = FakeCollection()
    collection.total_chunks = 12

    monkeypatch.setattr(vector_store, "_collection", collection)

    assert vector_store.count_chunks() == 12

