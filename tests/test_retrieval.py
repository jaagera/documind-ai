TEST_USER_ID = "00000000-0000-4000-8000-000000000001"

from app.rag import vector_store
class FakeVectors(list):
    def tolist(self):
        return list(self)


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        return FakeVectors([[0.1, 0.2] for _ in texts])


class FakeCollection:
    def __init__(self, result):
        self.result = result
        self.last_query = None

    def query(self, **kwargs):
        self.last_query = kwargs
        return self.result


def setup_retrieval(monkeypatch, result):
    collection = FakeCollection(result)

    monkeypatch.setattr(vector_store, "_embedder", FakeEmbedder())
    monkeypatch.setattr(vector_store, "_collection", collection)

    return collection


def test_retrieval_returns_multiple_chunks(monkeypatch):
    collection = setup_retrieval(
        monkeypatch,
        {
            "documents": [["Python is popular.", "Python supports AI."]],
            "metadatas": [
                [
                    {"filename": "python.txt", "page": 1},
                    {"filename": "ai.txt", "page": 2},
                ]
            ],
            "distances": [[0.1, 0.2]],
        },
    )

    results = vector_store.search_chunks("Tell me about Python", top_k=2, user_id=TEST_USER_ID)

    assert len(results) == 2
    assert results[0]["text"] == "Python is popular."
    assert results[1]["text"] == "Python supports AI."
    assert results[0]["metadata"]["page"] == 1
    assert results[1]["metadata"]["page"] == 2


def test_retrieval_respects_top_k(monkeypatch):
    collection = setup_retrieval(
        monkeypatch,
        {
            "documents": [["Relevant information."]],
            "metadatas": [[{"filename": "notes.txt"}]],
            "distances": [[0.15]],
        },
    )

    vector_store.search_chunks("What is relevant?", top_k=7, user_id=TEST_USER_ID)

    assert collection.last_query["n_results"] == 7


def test_retrieval_handles_no_results(monkeypatch):
    setup_retrieval(
        monkeypatch,
        {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        },
    )

    results = vector_store.search_chunks("Unknown topic", user_id=TEST_USER_ID)

    assert results == []


def test_retrieval_handles_missing_metadata(monkeypatch):
    setup_retrieval(
        monkeypatch,
        {
            "documents": [["Some document text."]],
            "metadatas": [[None]],
            "distances": [[0.25]],
        },
    )

    results = vector_store.search_chunks("Find document", user_id=TEST_USER_ID)

    assert results[0]["metadata"] == {}


def test_retrieval_handles_missing_distance(monkeypatch):
    setup_retrieval(
        monkeypatch,
        {
            "documents": [["Some document text."]],
            "metadatas": [[{"filename": "notes.txt"}]],
            "distances": [[None]],
        },
    )

    results = vector_store.search_chunks("Find document", user_id=TEST_USER_ID)

    assert results[0]["distance"] is None
def test_retrieval_rejects_empty_question(monkeypatch):
    setup_retrieval(monkeypatch, {})

    import pytest

    with pytest.raises(ValueError, match="Question cannot be empty"):
        vector_store.search_chunks("", user_id=TEST_USER_ID)


def test_retrieval_rejects_zero_top_k(monkeypatch):
    setup_retrieval(monkeypatch, {})

    import pytest

    with pytest.raises(ValueError, match="positive integer"):
        vector_store.search_chunks("Python", top_k=0, user_id=TEST_USER_ID)


def test_retrieval_rejects_negative_top_k(monkeypatch):
    setup_retrieval(monkeypatch, {})

    import pytest

    with pytest.raises(ValueError, match="positive integer"):
        vector_store.search_chunks("Python", top_k=-1, user_id=TEST_USER_ID)
