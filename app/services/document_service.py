
import json
import uuid
from pathlib import Path

from pypdf import PdfReader

from app.core.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_UPLOAD_SIZE,
    STORAGE_DIR,
    UPLOAD_DIR,
)
from app.rag.chunker import split_text
from app.rag.vector_store import add_chunks

MANIFEST_PATH = STORAGE_DIR / "documents.json"
ALLOWED_EXTENSIONS = {".txt", ".pdf"}


def _read_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        return []

    try:
        return json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError):
        return []


def _write_manifest(documents: list[dict]) -> None:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    MANIFEST_PATH.write_text(
        json.dumps(
            documents,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _extract_pages(path: Path) -> list[tuple[int | None, str]]:
    if path.suffix.lower() == ".txt":
        return [
            (None, path.read_text(encoding="utf-8"))
        ]

    reader = PdfReader(str(path))

    return [
        (page_number, page.extract_text() or "")
        for page_number, page in enumerate(
            reader.pages,
            start=1,
        )
    ]


def ingest_file(filename: str, content: bytes) -> dict:
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Only PDF and TXT files are supported."
        )

    if not content:
        raise ValueError("The uploaded file is empty.")

    if len(content) > MAX_UPLOAD_SIZE:
        raise ValueError(
            f"File exceeds the "
            f"{MAX_UPLOAD_SIZE // (1024 * 1024)} MB limit."
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    document_id = str(uuid.uuid4())
    safe_name = Path(filename).name
    stored_path = UPLOAD_DIR / f"{document_id}{suffix}"

    stored_path.write_bytes(content)

    try:
        pages = _extract_pages(stored_path)

        chunk_texts: list[str] = []
        metadatas: list[dict] = []
        chunk_ids: list[str] = []

        for page_number, page_text in pages:
            chunks = split_text(
                page_text,
                CHUNK_SIZE,
                CHUNK_OVERLAP,
            )

            for chunk_index, chunk in enumerate(chunks):
                chunk_texts.append(chunk)

                metadatas.append({
                    "document_id": document_id,
                    "filename": safe_name,
                    "page": page_number or 0,
                    "chunk_index": chunk_index,
                })

                chunk_ids.append(
                    f"{document_id}-{page_number or 0}-{chunk_index}"
                )

        if not chunk_texts:
            raise ValueError(
                "No readable text was found. "
                "If this is a scanned PDF, OCR is not included yet."
            )

        add_chunks(
            chunk_texts,
            metadatas,
            chunk_ids,
        )

        document = {
            "id": document_id,
            "filename": safe_name,
            "file_type": suffix.lstrip("."),
            "pages": len(pages),
            "chunks": len(chunk_texts),
        }

        documents = _read_manifest()
        documents.append(document)

        _write_manifest(documents)

        return document

    
    except Exception:
        try:
            from app.rag.vector_store import delete_document_chunks

            delete_document_chunks(document_id)

        except Exception:
            pass

        finally:
            stored_path.unlink(missing_ok=True)

        raise


def list_documents() -> list[dict]:
    return _read_manifest()


def remove_document(document_id: str) -> bool:
    documents = _read_manifest()

    target = next(
        (
            doc for doc in documents
            if doc["id"] == document_id
        ),
        None,
    )

    if target is None:
        return False

    from app.rag.vector_store import (
        delete_document_chunks,
        get_document_chunks,
        restore_document_chunks,
    )

    stored_path = (
        UPLOAD_DIR
        / f"{document_id}.{target['file_type']}"
    )

    # Preserve the original uploaded file.
    original_file = (
        stored_path.read_bytes()
        if stored_path.exists()
        else None
    )

    # Preserve original vector IDs, text, metadata and embeddings.
    original_chunks = get_document_chunks(document_id)

    updated_documents = [
        doc for doc in documents
        if doc["id"] != document_id
    ]

    # Update the manifest before destructive operations.
    # If this fails, the file and vectors remain untouched.
    _write_manifest(updated_documents)

    try:
        # Remove the uploaded file.
        stored_path.unlink(missing_ok=True)

        # Remove the document's vector chunks.
        delete_document_chunks(document_id)

    except Exception:
        # Restore the uploaded file if it existed before deletion.
        if (
            original_file is not None
            and not stored_path.exists()
        ):
            stored_path.write_bytes(original_file)

        # Restore the original manifest.
        _write_manifest(documents)

        # Restore the original vector chunks.
        restore_document_chunks(original_chunks)

        # Preserve the original exception.
        raise

    return True

