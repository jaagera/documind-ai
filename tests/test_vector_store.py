
import pytest

from app.rag import vector_store


class FakeEmbeddings(list):
    def tolist(self):
        return list(self)


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        return FakeEmbeddings([
            [0.1, 0.2] for _ in texts
        ])


class FakeCollection:
    def __init__(self, result=None):
        self.result = result or {}
        self.last_get = None
        self.last_upsert = None
        self.last_delete = None
        self.last_add = None

    def get(self, **kwargs):
        self.last_get = kwargs
        return self.result

    def upsert(self, **kwargs):
        self.last_upsert = kwargs

    def delete(self, **kwargs):
        self.last_delete = kwargs

    def add(self, **kwargs):
        self.last_add = kwargs


def setup_vector_store(monkeypatch, result=None):
    collection = FakeCollection(result)

    monkeypatch.setattr(
        vector_store, "_collection", collection
    )
    monkeypatch.setattr(
        vector_store, "_embedder", FakeEmbedder()
    )

    return collection


def test_get_document_chunks_returns_chunks(monkeypatch):
    collection = setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1", "chunk-2"],
            "documents": ["First chunk", "Second chunk"],
            "metadatas": [
                {"document_id": "doc-1", "page": 1},
                {"document_id": "doc-1", "page": 2},
            ],
            "embeddings": FakeEmbeddings([
                [0.1, 0.2],
                [0.3, 0.4],
            ]),
        },
    )

    results = vector_store.get_document_chunks("doc-1")

    assert len(results) == 2
    assert results[0]["id"] == "chunk-1"
    assert results[0]["text"] == "First chunk"
    assert results[0]["embedding"] == [0.1, 0.2]
    assert collection.last_get["where"] == {
        "document_id": "doc-1"
    }


def test_get_document_chunks_sorts_by_page_and_index(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-3", "chunk-1", "chunk-2"],
            "documents": ["Third", "First", "Second"],
            "metadatas": [
                {"page": 2, "chunk_index": 0},
                {"page": 1, "chunk_index": 0},
                {"page": 1, "chunk_index": 1},
            ],
            "embeddings": FakeEmbeddings([
                [0.3, 0.4],
                [0.1, 0.2],
                [0.2, 0.3],
            ]),
        },
    )

    results = vector_store.get_document_chunks("doc-1")

    assert [chunk["id"] for chunk in results] == [
        "chunk-1",
        "chunk-2",
        "chunk-3",
    ]


def test_get_document_chunks_handles_empty_results(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": [],
            "documents": [],
            "metadatas": [],
            "embeddings": [],
        },
    )

    results = vector_store.get_document_chunks("doc-1")

    assert results == []


def test_get_document_chunks_rejects_empty_id(monkeypatch):
    setup_vector_store(monkeypatch)

    with pytest.raises(ValueError, match="Document ID"):
        vector_store.get_document_chunks("")


def test_get_document_chunks_rejects_invalid_id(monkeypatch):
    setup_vector_store(monkeypatch)

    with pytest.raises(ValueError, match="Document ID"):
        vector_store.get_document_chunks(None)


def test_get_document_chunks_rejects_missing_embeddings(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1"],
            "documents": ["Some text"],
            "metadatas": [{}],
            "embeddings": None,
        },
    )

    with pytest.raises(ValueError, match="missing embeddings"):
        vector_store.get_document_chunks("doc-1")


def test_get_document_chunks_rejects_incomplete_data(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1"],
            "documents": ["Some text"],
            "metadatas": [],
            "embeddings": FakeEmbeddings([[0.1, 0.2]]),
        },
    )

    with pytest.raises(ValueError, match="incomplete"):
        vector_store.get_document_chunks("doc-1")


def test_restore_document_chunks_preserves_original_ids(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    chunks = [
        {
            "id": "chunk-1",
            "text": "First chunk",
            "metadata": {"document_id": "doc-1"},
            "embedding": [0.1, 0.2],
        },
        {
            "id": "chunk-2",
            "text": "Second chunk",
            "metadata": {"document_id": "doc-1"},
            "embedding": [0.3, 0.4],
        },
    ]

    vector_store.restore_document_chunks(chunks)

    assert collection.last_upsert["ids"] == [
        "chunk-1",
        "chunk-2",
    ]
    assert collection.last_upsert["documents"] == [
        "First chunk",
        "Second chunk",
    ]
    assert collection.last_upsert["embeddings"] == [
        [0.1, 0.2],
        [0.3, 0.4],
    ]


def test_restore_document_chunks_handles_empty_list(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    vector_store.restore_document_chunks([])

    assert collection.last_upsert is None


def test_delete_document_chunks_uses_document_id(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    vector_store.delete_document_chunks("doc-1")

    assert collection.last_delete == {
        "where": {"document_id": "doc-1"}
    }


def test_add_chunks_stores_embeddings(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    vector_store.add_chunks(
        ["First chunk", "Second chunk"],
        [
            {"document_id": "doc-1"},
            {"document_id": "doc-1"},
        ],
        ["chunk-1", "chunk-2"],
    )

    assert collection.last_add["ids"] == [
        "chunk-1",
        "chunk-2",
    ]
    assert len(collection.last_add["embeddings"]) == 2


def test_add_chunks_handles_empty_list(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    vector_store.add_chunks([], [], [])

    assert collection.last_add is None
