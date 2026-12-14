
import re

import chromadb
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

from app.core.config import (
    CHROMA_DIR,
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_EMBEDDING_DIMENSIONS,
    EMBEDDING_BATCH_SIZE,
    GEMINI_COLLECTION_NAME,
)


# --------------------------------------------------
# RETRIEVAL CONFIGURATION
# --------------------------------------------------

RRF_K = 60
CANDIDATE_MULTIPLIER = 3


# --------------------------------------------------
# INITIALIZE VECTOR DATABASE
# --------------------------------------------------

_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

_collection = _client.get_or_create_collection(
    name=GEMINI_COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


# --------------------------------------------------
# GEMINI CLIENT
# --------------------------------------------------

_gemini_client = None


def _get_gemini_client():
    """Initialize and reuse the Gemini API client."""
    global _gemini_client

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured."
        )

    if _gemini_client is None:
        _gemini_client = genai.Client(
            api_key=GEMINI_API_KEY
        )

    return _gemini_client


# --------------------------------------------------
# GEMINI EMBEDDING PROVIDER
# --------------------------------------------------

class GeminiEmbedder:
    """
    Gemini embedding provider.

    Retains the encode interface for compatibility
    with existing vector-store tests.
    """

    def encode(
        self,
        texts,
        normalize_embeddings=True,
        task_type="RETRIEVAL_DOCUMENT",
    ):
        if not texts:
            return []

        client = _get_gemini_client()
        all_embeddings = []

        for start in range(
            0,
            len(texts),
            EMBEDDING_BATCH_SIZE,
        ):
            batch = texts[
                start:start + EMBEDDING_BATCH_SIZE
            ]

            response = client.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=(
                        GEMINI_EMBEDDING_DIMENSIONS
                    ),
                ),
            )

            embeddings = response.embeddings or []

            if len(embeddings) != len(batch):
                raise RuntimeError(
                    "Gemini returned an unexpected "
                    "number of embeddings."
                )

            for embedding in embeddings:
                values = getattr(
                    embedding,
                    "values",
                    None,
                )

                if values is None:
                    raise RuntimeError(
                        "Gemini returned an empty embedding."
                    )

                if len(values) != GEMINI_EMBEDDING_DIMENSIONS:
                    raise RuntimeError(
                        "Gemini returned an embedding "
                        "with an unexpected dimension."
                    )

                all_embeddings.append(list(values))

        return all_embeddings


_embedder = GeminiEmbedder()


# --------------------------------------------------
# EMBEDDING HELPER
# --------------------------------------------------

def _embed_texts(
    texts: list[str],
    task_type: str,
) -> list[list[float]]:
    """
    Generate document or query embeddings.

    Supports fake encode-compatible embedders
    used by the existing automated tests.
    """

    if isinstance(_embedder, GeminiEmbedder):
        return _as_list(
            _embedder.encode(
                texts,
                normalize_embeddings=True,
                task_type=task_type,
            )
        )

    return _as_list(
        _embedder.encode(
            texts,
            normalize_embeddings=True,
        )
    )


# --------------------------------------------------
# VALIDATION AND HELPERS
# --------------------------------------------------

def validate_search(
    question: str,
    top_k: int,
) -> None:

    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "Question cannot be empty."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError(
            "top_k must be a positive integer."
        )


def _as_list(value):
    if value is None:
        return None

    if hasattr(value, "tolist"):
        return value.tolist()

    return list(value)


def _sort_value(value):
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))


# --------------------------------------------------
# TEXT TOKENIZATION
# --------------------------------------------------

def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        return []

    return re.findall(
        r"\w+",
        text.lower(),
    )


# --------------------------------------------------
# ADD DOCUMENT CHUNKS
# --------------------------------------------------

def add_chunks(
    texts: list[str],
    metadatas: list[dict],
    ids: list[str],
) -> None:

    if not texts:
        return

    if not (
        len(texts) == len(metadatas) == len(ids)
    ):
        raise ValueError(
            "Texts, metadata, and IDs must have equal lengths."
        )

    embeddings = _embed_texts(
        texts,
        task_type="RETRIEVAL_DOCUMENT",
    )

    _collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )


# --------------------------------------------------
# DELETE DOCUMENT CHUNKS
# --------------------------------------------------

def delete_document_chunks(
    document_id: str,
) -> None:

    if (
        not isinstance(document_id, str)
        or not document_id.strip()
    ):
        raise ValueError(
            "Document ID must be a non-empty string."
        )

    _collection.delete(
        where={"document_id": document_id}
    )


# --------------------------------------------------
# GET DOCUMENT CHUNKS
# --------------------------------------------------

def get_document_chunks(
    document_id: str,
) -> list[dict]:

    if (
        not isinstance(document_id, str)
        or not document_id.strip()
    ):
        raise ValueError(
            "Document ID must be a non-empty string."
        )

    result = _collection.get(
        where={"document_id": document_id},
        include=[
            "documents",
            "metadatas",
            "embeddings",
        ],
    )

    ids = result.get("ids") or []

    if not ids:
        return []

    documents = result.get("documents")
    metadatas = result.get("metadatas")
    embeddings = result.get("embeddings")

    if embeddings is None:
        raise ValueError(
            "Document chunks are missing embeddings."
        )

    embeddings = _as_list(embeddings)

    if not (
        len(ids)
        == len(documents or [])
        == len(metadatas or [])
        == len(embeddings)
    ):
        raise ValueError(
            "Document chunk data is incomplete."
        )

    chunks = []

    for index, chunk_id in enumerate(ids):
        chunks.append({
            "id": chunk_id,
            "text": documents[index],
            "metadata": metadatas[index] or {},
            "embedding": embeddings[index],
        })

    chunks.sort(
        key=lambda chunk: (
            _sort_value(
                chunk["metadata"].get("page", 0)
            ),
            _sort_value(
                chunk["metadata"].get("chunk_index", 0)
            ),
        )
    )

    return chunks


# --------------------------------------------------
# RESTORE DOCUMENT CHUNKS
# --------------------------------------------------

def restore_document_chunks(
    chunks: list[dict],
) -> None:

    if not chunks:
        return

    ids = [
        chunk["id"]
        for chunk in chunks
    ]

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in chunks
    ]

    embeddings = [
        chunk.get("embedding")
        for chunk in chunks
    ]

    if any(
        embedding is None
        for embedding in embeddings
    ):
        raise ValueError(
            "Cannot restore chunks without their embeddings."
        )

    _collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )


# --------------------------------------------------
# DENSE SEMANTIC SEARCH
# --------------------------------------------------

def search_chunks(
    question: str,
    top_k: int = 4,
) -> list[dict]:

    validate_search(question, top_k)

    question_embedding = _embed_texts(
        [question],
        task_type="RETRIEVAL_QUERY",
    )

    result = _collection.query(
        query_embeddings=question_embedding,
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    matches = []

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else None
        )

        distance = (
            distances[index]
            if index < len(distances)
            else None
        )

        chunk_id = (
            ids[index]
            if index < len(ids)
            else None
        )

        matches.append({
            "id": chunk_id,
            "text": document,
            "metadata": metadata or {},
            "distance": (
                float(distance)
                if distance is not None
                else None
            ),
        })

    return matches


# --------------------------------------------------
# BM25 KEYWORD SEARCH
# --------------------------------------------------

def search_keyword_chunks(
    question: str,
    top_k: int = 4,
) -> list[dict]:

    validate_search(question, top_k)

    result = _collection.get(
        include=[
            "documents",
            "metadatas",
        ],
    )

    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    if not ids:
        return []

    if not (
        len(ids) == len(documents) == len(metadatas)
    ):
        raise ValueError(
            "Keyword search data is incomplete."
        )

    tokenized_documents = [
        tokenize(document or "")
        for document in documents
    ]

    query_tokens = tokenize(question)

    if not query_tokens or not any(tokenized_documents):
        return []

    bm25 = BM25Okapi(tokenized_documents)

    scores = bm25.get_scores(query_tokens)

    query_token_set = set(query_tokens)

    candidates = []

    for index, tokens in enumerate(tokenized_documents):

        if not query_token_set.intersection(tokens):
            continue

        candidates.append({
            "id": ids[index],
            "text": documents[index],
            "metadata": metadatas[index] or {},
            "distance": None,
            "keyword_score": float(scores[index]),
        })

    candidates.sort(
        key=lambda item: item["keyword_score"],
        reverse=True,
    )

    return candidates[:top_k]


# --------------------------------------------------
# RECIPROCAL RANK FUSION
# --------------------------------------------------

def reciprocal_rank_fusion(
    rankings: list[list[dict]],
    k: int = RRF_K,
) -> list[dict]:

    if (
        not isinstance(k, int)
        or isinstance(k, bool)
        or k < 1
    ):
        raise ValueError(
            "k must be a positive integer."
        )

    fused = {}

    for ranking_index, ranking in enumerate(rankings):

        method = (
            "dense"
            if ranking_index == 0
            else "keyword"
            if ranking_index == 1
            else f"retrieval_{ranking_index}"
        )

        for rank, match in enumerate(ranking, start=1):

            chunk_id = match.get("id")

            if chunk_id is None:

                metadata_key = repr(
                    sorted(
                        (match.get("metadata") or {}).items(),
                        key=lambda item: str(item[0]),
                    )
                )

                key = (
                    "fallback",
                    match.get("text", ""),
                    metadata_key,
                )

            else:
                key = ("id", chunk_id)

            if key not in fused:
                fused[key] = {
                    "id": chunk_id,
                    "text": match.get("text", ""),
                    "metadata": match.get("metadata") or {},
                    "distance": None,
                    "retrieval_methods": [],
                    "hybrid_score": 0.0,
                }

            item = fused[key]

            item["hybrid_score"] += (
                1.0 / (k + rank)
            )

            if method not in item["retrieval_methods"]:
                item["retrieval_methods"].append(method)

            if (
                method == "dense"
                and match.get("distance") is not None
            ):
                item["distance"] = float(
                    match["distance"]
                )

    return sorted(
        fused.values(),
        key=lambda item: item["hybrid_score"],
        reverse=True,
    )


# --------------------------------------------------
# HYBRID SEARCH
# --------------------------------------------------

def search_hybrid_chunks(
    question: str,
    top_k: int = 4,
) -> list[dict]:

    validate_search(question, top_k)

    candidate_limit = (
        top_k * CANDIDATE_MULTIPLIER
    )

    dense_matches = search_chunks(
        question,
        top_k=candidate_limit,
    )

    keyword_matches = search_keyword_chunks(
        question,
        top_k=candidate_limit,
    )

    fused_results = reciprocal_rank_fusion(
        [
            dense_matches,
            keyword_matches,
        ]
    )

    return fused_results[:top_k]


# --------------------------------------------------
# COLLECTION INFORMATION
# --------------------------------------------------

def count_chunks() -> int:
    return _collection.count()


def get_collection_count() -> int:
    return count_chunks()

def get_collection_page(
    limit: int = 500,
    offset: int = 0,
) -> dict:
    """
    Retrieve one page of vector records without loading embeddings.

    This function is intended for storage inspection and
    reconciliation, not semantic retrieval.
    """

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError("limit must be a positive integer.")

    if (
        not isinstance(offset, int)
        or isinstance(offset, bool)
        or offset < 0
    ):
        raise ValueError("offset must be a non-negative integer.")

    return _collection.get(
        limit=limit,
        offset=offset,
        include=[
            "metadatas",
        ],
    )
