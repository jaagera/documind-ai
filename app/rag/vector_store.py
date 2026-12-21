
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
    """Gemini embedding provider."""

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
# EMBEDDING HELPERS
# --------------------------------------------------

def _as_list(value):
    if value is None:
        return None

    if hasattr(value, "tolist"):
        return value.tolist()

    return list(value)


def _embed_texts(
    texts: list[str],
    task_type: str,
) -> list[list[float]]:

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


def _validate_user_id(user_id: str) -> None:
    """Require a valid authenticated user identifier."""

    if (
        not isinstance(user_id, str)
        or not user_id.strip()
    ):
        raise ValueError(
            "A valid user ID is required."
        )


def _user_filter(user_id: str) -> dict:
    """Return an exact ChromaDB ownership filter."""

    _validate_user_id(user_id)

    return {
        "user_id": user_id,
    }


def _document_user_filter(
    document_id: str,
    user_id: str,
) -> dict:
    """Filter a document by both ID and owner."""

    _validate_user_id(user_id)

    if (
        not isinstance(document_id, str)
        or not document_id.strip()
    ):
        raise ValueError(
            "Document ID must be a non-empty string."
        )

    return {
        "$and": [
            {"document_id": document_id},
            {"user_id": user_id},
        ]
    }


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
    *,
    user_id: str,
) -> None:
    """Add chunks with mandatory ownership metadata."""

    _validate_user_id(user_id)

    if not (
        isinstance(texts, list)
        and isinstance(metadatas, list)
        and isinstance(ids, list)
    ):
        raise ValueError(
            "Texts, metadata, and IDs must be lists."
        )

    if not (
        len(texts) == len(metadatas) == len(ids)
    ):
        raise ValueError(
            "Texts, metadata, and IDs must have equal lengths."
        )

    if not texts:
        return

    if any(
        not isinstance(text, str) or not text.strip()
        for text in texts
    ):
        raise ValueError(
            "Every chunk must contain non-empty text."
        )

    if any(
        not isinstance(chunk_id, str) or not chunk_id.strip()
        for chunk_id in ids
    ):
        raise ValueError(
            "Every chunk ID must be a non-empty string."
        )

    if len(set(ids)) != len(ids):
        raise ValueError(
            "Chunk IDs must be unique."
        )

    secured_metadatas = []

    for metadata in metadatas:
        if not isinstance(metadata, dict):
            raise ValueError(
                "Chunk metadata must be an object."
            )

        secured_metadata = dict(metadata)

        if (
            "user_id" in secured_metadata
            and secured_metadata["user_id"] != user_id
        ):
            raise ValueError(
                "Chunk ownership metadata is inconsistent."
            )

        secured_metadata["user_id"] = user_id

        secured_metadatas.append(
            secured_metadata
        )

    embeddings = _embed_texts(
        texts,
        task_type="RETRIEVAL_DOCUMENT",
    )

    if len(embeddings) != len(texts):
        raise RuntimeError(
            "Embedding count does not match chunk count."
        )

    _collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=secured_metadatas,
    )


# --------------------------------------------------
# DELETE DOCUMENT CHUNKS
# --------------------------------------------------

def delete_document_chunks(
    document_id: str,
    *,
    user_id: str,
) -> None:
    """Delete only chunks belonging to the specified user."""

    _collection.delete(
        where=_document_user_filter(
            document_id,
            user_id,
        ),
    )


# --------------------------------------------------
# GET DOCUMENT CHUNKS
# --------------------------------------------------

def get_document_chunks(
    document_id: str,
    *,
    user_id: str,
) -> list[dict]:
    """Retrieve only the specified user's chunks."""

    result = _collection.get(
        where=_document_user_filter(
            document_id,
            user_id,
        ),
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

    if documents is None or metadatas is None:
        raise ValueError(
            "Document chunks are incomplete."
        )

    embeddings = _as_list(embeddings)

    if not (
        len(ids)
        == len(documents)
        == len(metadatas)
        == len(embeddings)
    ):
        raise ValueError(
            "Document chunk data is incomplete."
        )

    chunks = []

    for index, chunk_id in enumerate(ids):
        metadata = metadatas[index]

        if (
            not isinstance(metadata, dict)
            or metadata.get("user_id") != user_id
            or metadata.get("document_id") != document_id
        ):
            raise ValueError(
                "Retrieved chunk ownership is inconsistent."
            )

        chunks.append({
            "id": chunk_id,
            "text": documents[index],
            "metadata": metadata,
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
    *,
    user_id: str,
) -> None:
    """Restore original chunks with strict ownership validation."""

    _validate_user_id(user_id)

    if not isinstance(chunks, list):
        raise ValueError(
            "Chunks must be provided as a list."
        )

    if not chunks:
        return

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    expected_document_id = None

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError(
                "Invalid chunk data."
            )

        metadata = chunk.get("metadata")

        if not isinstance(metadata, dict):
            raise ValueError(
                "Chunk metadata must be an object."
            )

        if metadata.get("user_id") != user_id:
            raise ValueError(
                "Cannot restore chunks belonging to another user."
            )

        document_id = metadata.get("document_id")

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):
            raise ValueError(
                "Chunk document ID is missing."
            )

        if expected_document_id is None:
            expected_document_id = document_id
        elif document_id != expected_document_id:
            raise ValueError(
                "Cannot restore chunks from multiple documents."
            )

        chunk_id = chunk.get("id")
        document = chunk.get("text")
        embedding = chunk.get("embedding")

        if (
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
        ):
            raise ValueError(
                "Chunk ID must be a non-empty string."
            )

        if not isinstance(document, str):
            raise ValueError(
                "Chunk text must be a string."
            )

        if embedding is None:
            raise ValueError(
                "Cannot restore chunks without embeddings."
            )

        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()

        if not isinstance(embedding, (list, tuple)):
            raise ValueError(
                "Invalid chunk embedding."
            )

        ids.append(chunk_id)
        documents.append(document)
        metadatas.append(dict(metadata))
        embeddings.append(list(embedding))

    if len(set(ids)) != len(ids):
        raise ValueError(
            "Restored chunk IDs must be unique."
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
    *,
    user_id: str,
) -> list[dict]:
    """Search only the authenticated user's documents."""

    validate_search(question, top_k)

    ownership_filter = _user_filter(user_id)

    question_embedding = _embed_texts(
        [question],
        task_type="RETRIEVAL_QUERY",
    )

    result = _collection.query(
        query_embeddings=question_embedding,
        n_results=top_k,
        where=ownership_filter,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    documents = (result.get("documents") or [[]])[0]
    ids = (result.get("ids") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    if not documents:
        return []

    matches = []

    for index, document in enumerate(documents):
        if not isinstance(document, str):
            raise ValueError(
                "Retrieved document text is invalid."
            )

        chunk_id = (
            ids[index]
            if index < len(ids)
            else None
        )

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

        if metadata is None:
            metadata = {}

        if not isinstance(metadata, dict):
            raise ValueError(
                "Retrieved chunk metadata is invalid."
            )

        if (
            "user_id" in metadata
            and metadata["user_id"] != user_id
        ):
            raise ValueError(
                "Retrieved chunk ownership is inconsistent."
            )

        matches.append({
            "id": chunk_id,
            "text": document,
            "metadata": metadata,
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
    *,
    user_id: str,
) -> list[dict]:
    """Run BM25 exclusively against the authenticated user's chunks."""

    validate_search(question, top_k)

    ownership_filter = _user_filter(user_id)

    result = _collection.get(
        where=ownership_filter,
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
        metadata = metadatas[index]

        if (
            not isinstance(metadata, dict)
            or metadata.get("user_id") != user_id
        ):
            raise ValueError(
                "Retrieved chunk ownership is inconsistent."
            )

        if not query_token_set.intersection(tokens):
            continue

        candidates.append({
            "id": ids[index],
            "text": documents[index],
            "metadata": metadata,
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
            if not isinstance(match, dict):
                raise ValueError(
                    "Invalid retrieval result."
                )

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
    *,
    user_id: str,
) -> list[dict]:
    """Combine dense and keyword retrieval for one user only."""

    validate_search(question, top_k)

    _validate_user_id(user_id)

    candidate_limit = (
        top_k * CANDIDATE_MULTIPLIER
    )

    dense_matches = search_chunks(
        question,
        top_k=candidate_limit,
        user_id=user_id,
    )

    keyword_matches = search_keyword_chunks(
        question,
        top_k=candidate_limit,
        user_id=user_id,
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
    """Retrieve one page of vector records without embeddings."""

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
    ):
        raise ValueError(
            "limit must be a positive integer."
        )

    if (
        not isinstance(offset, int)
        or isinstance(offset, bool)
        or offset < 0
    ):
        raise ValueError(
            "offset must be a non-negative integer."
        )

    return _collection.get(
        limit=limit,
        offset=offset,
        include=[
            "metadatas",
        ],
    )
