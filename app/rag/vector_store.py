import chromadb
from sentence_transformers import SentenceTransformer

from app.core.config import CHROMA_DIR, EMBEDDING_MODEL


CHROMA_DIR.mkdir(parents=True, exist_ok=True)

_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

_collection = _client.get_or_create_collection(
    name="documind_documents",
    metadata={"hnsw:space": "cosine"},
)

_embedder = SentenceTransformer(EMBEDDING_MODEL)


def add_chunks(chunks: list[str], metadatas: list[dict], ids: list[str]) -> None:
    if not chunks:
        return

    vectors = _embedder.encode(
        chunks,
        normalize_embeddings=True,
    ).tolist()

    _collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
        embeddings=vectors,
    )


def search_chunks(question: str, top_k: int = 4) -> list[dict]:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    vector = _embedder.encode(
        [question],
        normalize_embeddings=True,
    ).tolist()

    result = _collection.query(
        query_embeddings=vector,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    matches = []

    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):
        matches.append({
            "text": document,
            "metadata": metadata or {},
            "distance": float(distance) if distance is not None else None,
        })

    return matches


def delete_document_chunks(document_id: str) -> None:
    _collection.delete(where={"document_id": document_id})


def count_chunks() -> int:
    return _collection.count()


def get_document_chunks(document_id: str) -> list[dict]:
    """Retrieve all chunks belonging to a specific document."""

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    result = _collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas", "embeddings"],
    )

    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    embeddings = result.get("embeddings")

    if not ids:
        return []

    if embeddings is None:
        raise ValueError("Document chunks are missing embeddings.")

    if not (
        len(ids) == len(documents)
        == len(metadatas) == len(embeddings)
    ):
        raise ValueError("Document chunk data is incomplete.")

    matches = []

    for chunk_id, document, metadata, embedding in zip(
        ids, documents, metadatas, embeddings
    ):
        if document is None or metadata is None or embedding is None:
            raise ValueError("Document chunk data is incomplete.")

        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()
        else:
            embedding = list(embedding)

        matches.append({
            "id": chunk_id,
            "text": document,
            "metadata": metadata,
            "embedding": embedding,
            "distance": None,
        })

    matches.sort(
        key=lambda match: (
            match["metadata"].get("page", 0),
            match["metadata"].get("chunk_index", 0),
        )
    )

    return matches


def restore_document_chunks(chunks: list[dict]) -> None:
    """Restore document chunks using their original IDs and embeddings."""

    if not chunks:
        return

    _collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
        embeddings=[chunk["embedding"] for chunk in chunks],
    )