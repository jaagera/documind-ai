import pytest

from app.rag import vector_store


TEST_USER_ID = "00000000-0000-4000-8000-000000000001"
TEST_USER_2_ID = "00000000-0000-4000-8000-000000000002"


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
        self.last_query = None
        self.last_upsert = None
        self.last_add = None
        self.last_delete = None

    def get(self, **kwargs):
        self.last_get = kwargs
        return self.result

    def query(self, **kwargs):
        self.last_query = kwargs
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


# --------------------------------------------------
# GET DOCUMENT CHUNKS
# --------------------------------------------------

def test_get_document_chunks_returns_chunks(monkeypatch):
    collection = setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1", "chunk-2"],
            "documents": ["First chunk", "Second chunk"],
            "metadatas": [
                {
                    "document_id": "doc-1",
                    "user_id": TEST_USER_ID,
                    "page": 1,
                },
                {
                    "document_id": "doc-1",
                    "user_id": TEST_USER_ID,
                    "page": 2,
                },
            ],
            "embeddings": FakeEmbeddings([
                [0.1, 0.2],
                [0.3, 0.4],
            ]),
        },
    )

    results = vector_store.get_document_chunks(
        "doc-1",
        user_id=TEST_USER_ID,
    )

    assert len(results) == 2
    assert results[0]["id"] == "chunk-1"
    assert results[0]["text"] == "First chunk"
    assert results[0]["embedding"] == [0.1, 0.2]

    assert collection.last_get["where"] == {
        "$and": [
            {"document_id": "doc-1"},
            {"user_id": TEST_USER_ID},
        ]
    }


def test_get_document_chunks_sorts_by_page_and_index(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-3", "chunk-1", "chunk-2"],
            "documents": ["Third", "First", "Second"],
            "metadatas": [
                {
                    "document_id": "doc-1",
                    "user_id": TEST_USER_ID,
                    "page": 2,
                    "chunk_index": 0,
                },
                {
                    "document_id": "doc-1",
                    "user_id": TEST_USER_ID,
                    "page": 1,
                    "chunk_index": 0,
                },
                {
                    "document_id": "doc-1",
                    "user_id": TEST_USER_ID,
                    "page": 1,
                    "chunk_index": 1,
                },
            ],
            "embeddings": FakeEmbeddings([
                [0.3, 0.4],
                [0.1, 0.2],
                [0.2, 0.3],
            ]),
        },
    )

    results = vector_store.get_document_chunks(
        "doc-1",
        user_id=TEST_USER_ID,
    )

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

    results = vector_store.get_document_chunks(
        "doc-1",
        user_id=TEST_USER_ID,
    )

    assert results == []


def test_get_document_chunks_rejects_empty_id(monkeypatch):
    setup_vector_store(monkeypatch)

    with pytest.raises(ValueError, match="Document ID"):
        vector_store.get_document_chunks(
            "",
            user_id=TEST_USER_ID,
        )


def test_get_document_chunks_rejects_invalid_id(monkeypatch):
    setup_vector_store(monkeypatch)

    with pytest.raises(ValueError, match="Document ID"):
        vector_store.get_document_chunks(
            None,
            user_id=TEST_USER_ID,
        )


def test_get_document_chunks_rejects_missing_embeddings(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1"],
            "documents": ["Some text"],
            "metadatas": [
                {
                    "document_id": "doc-1",
                    "user_id": TEST_USER_ID,
                }
            ],
            "embeddings": None,
        },
    )

    with pytest.raises(ValueError, match="missing embeddings"):
        vector_store.get_document_chunks(
            "doc-1",
            user_id=TEST_USER_ID,
        )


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
        vector_store.get_document_chunks(
            "doc-1",
            user_id=TEST_USER_ID,
        )


def test_get_document_chunks_rejects_wrong_owner(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1"],
            "documents": ["Private content"],
            "metadatas": [
                {
                    "document_id": "doc-1",
                    "user_id": TEST_USER_2_ID,
                }
            ],
            "embeddings": FakeEmbeddings([[0.1, 0.2]]),
        },
    )

    with pytest.raises(ValueError, match="ownership"):
        vector_store.get_document_chunks(
            "doc-1",
            user_id=TEST_USER_ID,
        )


# --------------------------------------------------
# RESTORE DOCUMENT CHUNKS
# --------------------------------------------------

def test_restore_document_chunks_preserves_original_data_using_upsert(
    monkeypatch,
):
    collection = setup_vector_store(monkeypatch)

    chunks = [
        {
            "id": "chunk-1",
            "text": "First chunk",
            "metadata": {
                "document_id": "doc-1",
                "user_id": TEST_USER_ID,
                "page": 1,
            },
            "embedding": [0.1, 0.2],
        },
        {
            "id": "chunk-2",
            "text": "Second chunk",
            "metadata": {
                "document_id": "doc-1",
                "user_id": TEST_USER_ID,
                "page": 2,
            },
            "embedding": [0.3, 0.4],
        },
    ]

    vector_store.restore_document_chunks(
        chunks,
        user_id=TEST_USER_ID,
    )

    assert collection.last_upsert is not None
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

    assert collection.last_upsert["metadatas"] == [
        {
            "document_id": "doc-1",
            "user_id": TEST_USER_ID,
            "page": 1,
        },
        {
            "document_id": "doc-1",
            "user_id": TEST_USER_ID,
            "page": 2,
        },
    ]

    assert collection.last_add is None


def test_restore_document_chunks_handles_empty_list(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    vector_store.restore_document_chunks(
        [],
        user_id=TEST_USER_ID,
    )

    assert collection.last_upsert is None
    assert collection.last_add is None


def test_restore_document_chunks_rejects_another_user(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    chunks = [
        {
            "id": "chunk-1",
            "text": "Private content",
            "metadata": {
                "document_id": "doc-1",
                "user_id": TEST_USER_2_ID,
            },
            "embedding": [0.1, 0.2],
        }
    ]

    with pytest.raises(ValueError, match="another user"):
        vector_store.restore_document_chunks(
            chunks,
            user_id=TEST_USER_ID,
        )

    assert collection.last_upsert is None
    assert collection.last_add is None


def test_restore_document_chunks_rejects_mixed_owners(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    chunks = [
        {
            "id": "chunk-1",
            "text": "First",
            "metadata": {
                "document_id": "doc-1",
                "user_id": TEST_USER_ID,
            },
            "embedding": [0.1, 0.2],
        },
        {
            "id": "chunk-2",
            "text": "Second",
            "metadata": {
                "document_id": "doc-1",
                "user_id": TEST_USER_2_ID,
            },
            "embedding": [0.3, 0.4],
        },
    ]

    with pytest.raises(ValueError, match="another user"):
        vector_store.restore_document_chunks(
            chunks,
            user_id=TEST_USER_ID,
        )

    assert collection.last_upsert is None
    assert collection.last_add is None


def test_restore_document_chunks_rejects_mixed_documents(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    chunks = [
        {
            "id": "chunk-1",
            "text": "First",
            "metadata": {
                "document_id": "doc-1",
                "user_id": TEST_USER_ID,
            },
            "embedding": [0.1, 0.2],
        },
        {
            "id": "chunk-2",
            "text": "Second",
            "metadata": {
                "document_id": "doc-2",
                "user_id": TEST_USER_ID,
            },
            "embedding": [0.3, 0.4],
        },
    ]

    with pytest.raises(ValueError):
        vector_store.restore_document_chunks(
            chunks,
            user_id=TEST_USER_ID,
        )

    assert collection.last_upsert is None
    assert collection.last_add is None


# --------------------------------------------------
# DELETE DOCUMENT CHUNKS
# --------------------------------------------------

def test_delete_document_chunks_uses_document_and_user_id(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    vector_store.delete_document_chunks(
        "doc-1",
        user_id=TEST_USER_ID,
    )

    assert collection.last_delete["where"] == {
        "$and": [
            {"document_id": "doc-1"},
            {"user_id": TEST_USER_ID},
        ]
    }


# --------------------------------------------------
# ADD CHUNKS
# --------------------------------------------------

def test_add_chunks_stores_embeddings(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    vector_store.add_chunks(
        ["First chunk", "Second chunk"],
        [
            {"document_id": "doc-1"},
            {"document_id": "doc-1"},
        ],
        ["chunk-1", "chunk-2"],
        user_id=TEST_USER_ID,
    )

    assert collection.last_add["ids"] == ["chunk-1", "chunk-2"]
    assert len(collection.last_add["embeddings"]) == 2
    assert collection.last_add["metadatas"] == [
        {
            "document_id": "doc-1",
            "user_id": TEST_USER_ID,
        },
        {
            "document_id": "doc-1",
            "user_id": TEST_USER_ID,
        },
    ]


def test_add_chunks_handles_empty_list(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    vector_store.add_chunks(
        [],
        [],
        [],
        user_id=TEST_USER_ID,
    )

    assert collection.last_add is None


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def test_tokenize_normalizes_text():
    result = vector_store.tokenize(
        "RAG combines AI, Python 3.12, and FASTAPI!"
    )

    assert result == [
        "rag",
        "combines",
        "ai",
        "python",
        "3",
        "12",
        "and",
        "fastapi",
    ]


def test_tokenize_handles_non_string_input():
    assert vector_store.tokenize(None) == []
    assert vector_store.tokenize(123) == []


def test_tokenize_handles_empty_text():
    assert vector_store.tokenize("") == []


# --------------------------------------------------
# KEYWORD RETRIEVAL
# --------------------------------------------------

def test_search_keyword_chunks_returns_matching_documents(monkeypatch):
    collection = setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1", "chunk-2", "chunk-3"],
            "documents": [
                "Python is used for AI engineering.",
                "JavaScript is used for frontend development.",
                "Python supports machine learning.",
            ],
            "metadatas": [
                {
                    "filename": "python.txt",
                    "user_id": TEST_USER_ID,
                },
                {
                    "filename": "javascript.txt",
                    "user_id": TEST_USER_ID,
                },
                {
                    "filename": "ml.txt",
                    "user_id": TEST_USER_ID,
                },
            ],
        },
    )

    results = vector_store.search_keyword_chunks(
        "Python AI",
        top_k=3,
        user_id=TEST_USER_ID,
    )

    assert len(results) == 2
    assert {item["id"] for item in results} == {
        "chunk-1",
        "chunk-3",
    }

    for item in results:
        assert item["distance"] is None
        assert isinstance(item["keyword_score"], float)
        assert "metadata" in item

    assert collection.last_get["include"] == [
        "documents",
        "metadatas",
    ]
    assert collection.last_get["where"] == {
        "user_id": TEST_USER_ID
    }


def test_search_keyword_chunks_returns_empty_for_empty_collection(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": [],
            "documents": [],
            "metadatas": [],
        },
    )

    assert vector_store.search_keyword_chunks(
        "Python",
        user_id=TEST_USER_ID,
    ) == []


def test_search_keyword_chunks_returns_empty_for_unmatched_query(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1"],
            "documents": ["Python is useful for AI."],
            "metadatas": [
                {"user_id": TEST_USER_ID}
            ],
        },
    )

    results = vector_store.search_keyword_chunks(
        "unrelateddatabase",
        user_id=TEST_USER_ID,
    )

    assert results == []


@pytest.mark.parametrize(
    "question, top_k",
    [
        ("", 4),
        ("   ", 4),
        ("Python", 0),
        ("Python", -1),
        ("Python", 1.5),
        ("Python", True),
    ],
)
def test_search_keyword_chunks_rejects_invalid_arguments(
    monkeypatch,
    question,
    top_k,
):
    setup_vector_store(monkeypatch)

    with pytest.raises(ValueError):
        vector_store.search_keyword_chunks(
            question,
            top_k=top_k,
            user_id=TEST_USER_ID,
        )


def test_search_keyword_chunks_rejects_incomplete_data(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1", "chunk-2"],
            "documents": ["Python AI"],
            "metadatas": [{}],
        },
    )

    with pytest.raises(ValueError, match="incomplete"):
        vector_store.search_keyword_chunks(
            "Python",
            user_id=TEST_USER_ID,
        )


def test_keyword_search_rejects_another_users_chunks(monkeypatch):
    collection = setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-b"],
            "documents": ["Python AI private content"],
            "metadatas": [
                {
                    "document_id": "doc-b",
                    "user_id": TEST_USER_2_ID,
                }
            ],
        },
    )

    with pytest.raises(ValueError, match="ownership"):
        vector_store.search_keyword_chunks(
            "Python AI",
            user_id=TEST_USER_ID,
        )

    assert collection.last_get["where"] == {
        "user_id": TEST_USER_ID,
    }


# --------------------------------------------------
# RECIPROCAL RANK FUSION
# --------------------------------------------------

def test_reciprocal_rank_fusion_combines_rankings():
    dense_results = [
        {
            "id": "chunk-1",
            "text": "Python AI",
            "metadata": {},
            "distance": 0.2,
        },
        {
            "id": "chunk-2",
            "text": "Machine learning",
            "metadata": {},
            "distance": 0.3,
        },
    ]

    keyword_results = [
        {
            "id": "chunk-2",
            "text": "Machine learning",
            "metadata": {},
            "distance": None,
            "keyword_score": 2.5,
        },
        {
            "id": "chunk-3",
            "text": "Python engineering",
            "metadata": {},
            "distance": None,
            "keyword_score": 1.5,
        },
    ]

    results = vector_store.reciprocal_rank_fusion(
        [dense_results, keyword_results]
    )

    assert len(results) == 3

    chunk_2 = next(
        item for item in results
        if item["id"] == "chunk-2"
    )

    assert chunk_2["retrieval_methods"] == [
        "dense",
        "keyword",
    ]
    assert chunk_2["distance"] == 0.3
    assert chunk_2["hybrid_score"] == pytest.approx(
        (1 / 62) + (1 / 61)
    )


def test_reciprocal_rank_fusion_preserves_dense_distance():
    results = vector_store.reciprocal_rank_fusion(
        [
            [
                {
                    "id": "chunk-1",
                    "text": "Python AI",
                    "metadata": {},
                    "distance": 0.25,
                }
            ],
            [
                {
                    "id": "chunk-1",
                    "text": "Python AI",
                    "metadata": {},
                    "distance": None,
                    "keyword_score": 1.5,
                }
            ],
        ]
    )

    assert len(results) == 1
    assert results[0]["distance"] == 0.25


def test_reciprocal_rank_fusion_sorts_by_hybrid_score():
    results = vector_store.reciprocal_rank_fusion(
        [
            [
                {"id": "chunk-1", "text": "First", "metadata": {}},
                {"id": "chunk-2", "text": "Second", "metadata": {}},
            ],
            [
                {"id": "chunk-2", "text": "Second", "metadata": {}},
                {"id": "chunk-1", "text": "First", "metadata": {}},
            ],
        ]
    )

    assert results[0]["hybrid_score"] == pytest.approx(
        results[1]["hybrid_score"]
    )


def test_reciprocal_rank_fusion_handles_missing_ids():
    results = vector_store.reciprocal_rank_fusion(
        [
            [
                {
                    "text": "Same text",
                    "metadata": {"filename": "a.txt"},
                    "distance": 0.2,
                }
            ],
            [
                {
                    "text": "Same text",
                    "metadata": {"filename": "a.txt"},
                    "distance": None,
                    "keyword_score": 1.0,
                }
            ],
        ]
    )

    assert len(results) == 1
    assert set(results[0]["retrieval_methods"]) == {
        "dense",
        "keyword",
    }


@pytest.mark.parametrize(
    "invalid_k",
    [0, -1, 1.5, True],
)
def test_reciprocal_rank_fusion_rejects_invalid_k(invalid_k):
    with pytest.raises(ValueError, match="k must"):
        vector_store.reciprocal_rank_fusion(
            [],
            k=invalid_k,
        )


# --------------------------------------------------
# HYBRID SEARCH
# --------------------------------------------------

def test_search_hybrid_chunks_combines_both_retrievers(monkeypatch):
    calls = {}

    def fake_dense_search(question, top_k, *, user_id):
        calls["dense"] = (question, top_k, user_id)
        return [
            {
                "id": "chunk-1",
                "text": "Python AI",
                "metadata": {},
                "distance": 0.2,
            }
        ]

    def fake_keyword_search(question, top_k, *, user_id):
        calls["keyword"] = (question, top_k, user_id)
        return [
            {
                "id": "chunk-2",
                "text": "Python engineering",
                "metadata": {},
                "distance": None,
                "keyword_score": 1.5,
            }
        ]

    monkeypatch.setattr(
        vector_store,
        "search_chunks",
        fake_dense_search,
    )
    monkeypatch.setattr(
        vector_store,
        "search_keyword_chunks",
        fake_keyword_search,
    )

    results = vector_store.search_hybrid_chunks(
        "Python",
        top_k=3,
        user_id=TEST_USER_ID,
    )

    assert calls["dense"] == ("Python", 9, TEST_USER_ID)
    assert calls["keyword"] == ("Python", 9, TEST_USER_ID)
    assert len(results) == 2


def test_search_hybrid_chunks_limits_final_results(monkeypatch):
    monkeypatch.setattr(
        vector_store,
        "search_chunks",
        lambda question, top_k, *, user_id: [
            {
                "id": f"dense-{index}",
                "text": f"Dense result {index}",
                "metadata": {"user_id": user_id},
                "distance": 0.2,
            }
            for index in range(top_k)
        ],
    )

    monkeypatch.setattr(
        vector_store,
        "search_keyword_chunks",
        lambda question, top_k, *, user_id: [],
    )

    results = vector_store.search_hybrid_chunks(
        "Python",
        top_k=2,
        user_id=TEST_USER_ID,
    )

    assert len(results) == 2


@pytest.mark.parametrize(
    "question, top_k",
    [
        ("", 4),
        ("   ", 4),
        ("Python", 0),
        ("Python", -1),
        ("Python", 1.5),
        ("Python", True),
    ],
)
def test_search_hybrid_chunks_rejects_invalid_arguments(
    question,
    top_k,
):
    with pytest.raises(ValueError):
        vector_store.search_hybrid_chunks(
            question,
            top_k=top_k,
            user_id=TEST_USER_ID,
        )


def test_hybrid_search_passes_same_user_to_both_retrievers(monkeypatch):
    calls = {}

    def fake_dense(question, top_k, *, user_id):
        calls["dense"] = user_id
        return []

    def fake_keyword(question, top_k, *, user_id):
        calls["keyword"] = user_id
        return []

    monkeypatch.setattr(
        vector_store,
        "search_chunks",
        fake_dense,
    )
    monkeypatch.setattr(
        vector_store,
        "search_keyword_chunks",
        fake_keyword,
    )

    results = vector_store.search_hybrid_chunks(
        "Python AI",
        user_id=TEST_USER_ID,
    )

    assert results == []
    assert calls == {
        "dense": TEST_USER_ID,
        "keyword": TEST_USER_ID,
    }


# --------------------------------------------------
# DENSE SEARCH SECURITY TESTS
# --------------------------------------------------

def test_dense_search_applies_user_ownership_filter(monkeypatch):
    collection = setup_vector_store(
        monkeypatch,
        {
            "ids": [["chunk-a"]],
            "documents": [["Private Python content"]],
            "metadatas": [[
                {
                    "document_id": "doc-a",
                    "user_id": TEST_USER_ID,
                }
            ]],
            "distances": [[0.2]],
        },
    )

    results = vector_store.search_chunks(
        "Python AI",
        user_id=TEST_USER_ID,
    )

    assert len(results) == 1
    assert collection.last_query["where"] == {
        "user_id": TEST_USER_ID,
    }


def test_dense_search_rejects_another_users_chunks(monkeypatch):
    setup_vector_store(
        monkeypatch,
        {
            "ids": [["chunk-b"]],
            "documents": [["Another user's private content"]],
            "metadatas": [[
                {
                    "document_id": "doc-b",
                    "user_id": TEST_USER_2_ID,
                }
            ]],
            "distances": [[0.2]],
        },
    )

    with pytest.raises(ValueError, match="ownership"):
        vector_store.search_chunks(
            "Python AI",
            user_id=TEST_USER_ID,
        )


# --------------------------------------------------
# COLLECTION PAGINATION
# --------------------------------------------------

def test_get_collection_page_uses_default_pagination(monkeypatch):
    collection = setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-1"],
            "metadatas": [{"document_id": "doc-1"}],
        },
    )

    result = vector_store.get_collection_page()

    assert result["ids"] == ["chunk-1"]
    assert collection.last_get == {
        "limit": 500,
        "offset": 0,
        "include": ["metadatas"],
    }


def test_get_collection_page_uses_custom_pagination(monkeypatch):
    collection = setup_vector_store(
        monkeypatch,
        {
            "ids": ["chunk-2"],
            "metadatas": [{"document_id": "doc-2"}],
        },
    )

    vector_store.get_collection_page(
        limit=100,
        offset=200,
    )

    assert collection.last_get == {
        "limit": 100,
        "offset": 200,
        "include": ["metadatas"],
    }


@pytest.mark.parametrize(
    "limit",
    [0, -1, 1.5, True, "100", None],
)
def test_get_collection_page_rejects_invalid_limit(monkeypatch, limit):
    setup_vector_store(monkeypatch)

    with pytest.raises(
        ValueError,
        match="limit must be a positive integer",
    ):
        vector_store.get_collection_page(limit=limit)


@pytest.mark.parametrize(
    "offset",
    [-1, 1.5, True, "100", None],
)
def test_get_collection_page_rejects_invalid_offset(monkeypatch, offset):
    setup_vector_store(monkeypatch)

    with pytest.raises(
        ValueError,
        match="offset must be a non-negative integer",
    ):
        vector_store.get_collection_page(offset=offset)


def test_get_collection_page_returns_empty_results(monkeypatch):
    collection = setup_vector_store(
        monkeypatch,
        {
            "ids": [],
            "metadatas": [],
        },
    )

    result = vector_store.get_collection_page()

    assert result == {
        "ids": [],
        "metadatas": [],
    }
    assert collection.last_get["limit"] == 500
    assert collection.last_get["offset"] == 0


# --------------------------------------------------
# MULTI-USER DELETE SECURITY
# --------------------------------------------------

def test_delete_document_chunks_scopes_deletion_to_user(monkeypatch):
    collection = setup_vector_store(monkeypatch)

    vector_store.delete_document_chunks(
        "doc-a",
        user_id=TEST_USER_2_ID,
    )

    assert collection.last_delete["where"] == {
        "$and": [
            {"document_id": "doc-a"},
            {"user_id": TEST_USER_2_ID},
        ]
    }