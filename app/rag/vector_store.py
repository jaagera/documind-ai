
import chromadb
from sentence_transformers import SentenceTransformer

from app.core.config import CHROMA_DIR, EMBEDDING_MODEL


# --------------------------------------------------
# CHROMA DATABASE INITIALIZATION
# --------------------------------------------------

CHROMA_DIR.mkdir(parents=True, exist_ok=True)

_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

_collection = _client.get_or_create_collection(
    name="documind_documents",
    metadata={"hnsw:space": "cosine"},
)

_embedder = SentenceTransformer(EMBEDDING_MODEL)


# --------------------------------------------------
# ADD DOCUMENT CHUNKS
# --------------------------------------------------

def add_chunks(
    chunks: list[dict] | list[str],
    metadatas: list[dict] | None = None,
    ids: list[str] | None = None,
) -> None:
    """
    Add document chunks to ChromaDB.

    Supports dictionary chunks or separate lists.
    """

    if not chunks:
        return

    if isinstance(chunks[0], dict):

        if metadatas is not None or ids is not None:
            raise ValueError(
                "Do not provide separate metadata or IDs "
                "when using dictionary chunks."
            )

        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValueError(
                    "All chunks must use the same format."
                )

            if not {"id", "text", "metadata"}.issubset(chunk):
                raise ValueError(
                    "Chunk is missing required fields."
                )

        ids = [chunk["id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

    else:
        documents = chunks

        if metadatas is None or ids is None:
            raise ValueError(
                "Metadatas and IDs are required."
            )

    if not (
        len(documents) == len(metadatas) == len(ids)
    ):
        raise ValueError(
            "Chunks, metadatas and IDs must have equal lengths."
        )

    vectors = _embedder.encode(
        documents,
        normalize_embeddings=True,
    ).tolist()

    _collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors,
    )


# --------------------------------------------------
# SEARCH DOCUMENT CHUNKS
# --------------------------------------------------

def search_chunks(
    question: str,
    top_k: int = 4,
) -> list[dict]:
    """
    Search for relevant document chunks using embeddings.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError(
            "top_k must be a positive integer."
        )

    vector = _embedder.encode(
        [question],
        normalize_embeddings=True,
    ).tolist()

    result = _collection.query(
        query_embeddings=vector,
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    matches = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances,
    ):
        matches.append({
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
# DELETE DOCUMENT CHUNKS
# --------------------------------------------------

def delete_document_chunks(document_id: str) -> None:
    """
    Delete all vector chunks belonging to a document.
    """

    if (
        not isinstance(document_id, str)
        or not document_id.strip()
    ):
        raise ValueError("Document ID cannot be empty.")

    _collection.delete(
        where={"document_id": document_id}
    )


# --------------------------------------------------
# COUNT STORED CHUNKS
# --------------------------------------------------

def count_chunks() -> int:
    """
    Return the total number of stored document chunks.
    """

    return _collection.count()


# --------------------------------------------------
# GET DOCUMENT CHUNKS
# --------------------------------------------------

def get_document_chunks(
    document_id: str,
) -> list[dict]:
    """
    Retrieve all chunks belonging to a document.

    Preserve original IDs, text, metadata and embeddings
    for reliable deletion recovery.
    """

    if (
        not isinstance(document_id, str)
        or not document_id.strip()
    ):
        raise ValueError("Document ID cannot be empty.")

    result = _collection.get(
        where={"document_id": document_id},
        include=[
            "documents",
            "metadatas",
            "embeddings",
        ],
    )

    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    embeddings = result.get("embeddings")

    if not ids:
        return []

    if embeddings is None:
        raise ValueError(
            "Document chunks are missing embeddings."
        )

    if not (
        len(ids)
        == len(documents)
        == len(metadatas)
        == len(embeddings)
    ):
        raise ValueError(
            "Document chunk data is incomplete."
        )

    matches = []

    for chunk_id, document, metadata, embedding in zip(
        ids,
        documents,
        metadatas,
        embeddings,
    ):
        if (
            document is None
            or metadata is None
            or embedding is None
        ):
            raise ValueError(
                "Document chunk data is incomplete."
            )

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

    # Preserve document order.
    matches.sort(
        key=lambda match: (
            match["metadata"].get("page", 0),
            match["metadata"].get("chunk_index", 0),
        )
    )

    return matches


# --------------------------------------------------
# RESTORE DOCUMENT CHUNKS
# --------------------------------------------------

def restore_document_chunks(
    chunks: list[dict],
) -> None:
    """
    Restore previously deleted document chunks.

    Uses original IDs, text, metadata and embeddings.

    Upsert prevents duplicate IDs during recovery.
    """

    if not isinstance(chunks, list):
        raise ValueError(
            "Chunks must be provided as a list."
        )

    if not chunks:
        return

    required_fields = {
        "id",
        "text",
        "metadata",
        "embedding",
    }

    for chunk in chunks:

        if not isinstance(chunk, dict):
            raise ValueError(
                "Each chunk must be a dictionary."
            )

        if not required_fields.issubset(chunk):
            raise ValueError(
                "Chunk is missing required recovery data."
            )

        if (
            not isinstance(chunk["id"], str)
            or not chunk["id"].strip()
        ):
            raise ValueError(
                "Chunk ID cannot be empty."
            )

        if not isinstance(chunk["text"], str):
            raise ValueError(
                "Chunk text must be a string."
            )

        if not isinstance(chunk["metadata"], dict):
            raise ValueError(
                "Chunk metadata must be a dictionary."
            )

        if not isinstance(chunk["embedding"], (list, tuple)):
            raise ValueError(
                "Chunk embedding must be a list or tuple."
            )

        if not chunk["embedding"]:
            raise ValueError(
                "Chunk embedding cannot be empty."
            )

    _collection.upsert(
        ids=[
            chunk["id"] for chunk in chunks
        ],
        documents=[
            chunk["text"] for chunk in chunks
        ],
        metadatas=[
            chunk["metadata"] for chunk in chunks
        ],
        embeddings=[
            chunk["embedding"] for chunk in chunks
        ],
    )
