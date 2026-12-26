import re
import hashlib
import json
import logging
import os
import tempfile
import uuid
from functools import wraps
from pathlib import Path
from threading import RLock

from pypdf import PdfReader

from app.core.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_UPLOAD_SIZE,
    MAX_PDF_PAGES,
    MAX_EXTRACTED_TEXT_SIZE,
    STORAGE_DIR,
    UPLOAD_DIR,
)
from app.rag.chunker import split_text
from app.rag.vector_store import add_chunks


logger = logging.getLogger(__name__)

MANIFEST_PATH = STORAGE_DIR / "documents.json"
ALLOWED_EXTENSIONS = {".txt", ".pdf"}

WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

_document_operation_lock = RLock()


def _synchronized_document_operation(function):
    """Serialize document operations within this process."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        with _document_operation_lock:
            return function(*args, **kwargs)

    return wrapper


class DuplicateDocumentError(ValueError):
    """Raised when identical document content already exists."""


class DocumentManifestError(RuntimeError):
    """Raised when the document manifest cannot be read safely."""


def _validate_user_id(user_id: str | uuid.UUID) -> str:
    """Validate and normalize an authenticated user's UUID."""

    if isinstance(user_id, uuid.UUID):
        return str(user_id)

    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A valid user ID is required.")

    try:
        return str(uuid.UUID(user_id))
    except (ValueError, TypeError, AttributeError):
        raise ValueError("A valid user ID is required.") from None


def _validate_manifest_documents(documents: list[dict]) -> None:
    """
    Validate document manifest records before reading or writing.

    Supports legacy records without user_id, file_type or content_hash.
    Legacy documents without user_id remain unowned.
    """

    if not isinstance(documents, list):
        raise ValueError("Document manifest must be a list.")

    seen_ids = set()

    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            raise ValueError(
                f"Document record at index {index} must be an object."
            )

        document_id = document.get("id")

        if (
            not isinstance(document_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", document_id)
        ):
            raise ValueError(
                f"Document at index {index} has an invalid ID."
            )

        if document_id.upper() in WINDOWS_RESERVED_NAMES:
            raise ValueError(
                f"Document at index {index} has a reserved ID."
            )

        if document_id in seen_ids:
            raise ValueError(f"Duplicate document ID: {document_id}")

        seen_ids.add(document_id)

        # Missing or null user_id is permitted only for legacy records.
        owner_id = document.get("user_id")

        if owner_id is not None:
            try:
                normalized_owner_id = _validate_user_id(owner_id)
            except ValueError:
                raise ValueError(
                    f"Document {document_id} has an invalid user ID."
                ) from None

            if normalized_owner_id != owner_id:
                raise ValueError(
                    f"Document {document_id} has a non-normalized user ID."
                )

        filename = document.get("filename")

        reserved_name = (
            filename.split(".", 1)[0].rstrip(" .").upper()
            if isinstance(filename, str)
            else ""
        )

        if (
            not isinstance(filename, str)
            or not filename.strip()
            or filename.endswith((" ", "."))
            or filename in {".", ".."}
            or "/" in filename
            or "\\" in filename
            or any(character in '<>:"/\\|?*' for character in filename)
            or any(ord(character) < 32 for character in filename)
            or Path(filename).name != filename
            or reserved_name in WINDOWS_RESERVED_NAMES
        ):
            raise ValueError(
                f"Document {document_id} has an unsafe filename."
            )

        suffix = Path(filename).suffix.lower()

        if suffix not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Document {document_id} has an unsupported filename extension."
            )

        if "file_type" in document:
            file_type = document["file_type"]

            if (
                not isinstance(file_type, str)
                or file_type not in {"pdf", "txt"}
            ):
                raise ValueError(
                    f"Document {document_id} has an invalid file type."
                )

            if suffix != f".{file_type}":
                raise ValueError(
                    f"Document {document_id} has a mismatched file type."
                )

        for field in ("pages", "chunks"):
            if field in document:
                value = document[field]

                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value <= 0
                ):
                    raise ValueError(
                        f"Document {document_id} has an invalid {field} value."
                    )

        if "content_hash" in document:
            content_hash = document["content_hash"]

            if (
                not isinstance(content_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", content_hash)
            ):
                raise ValueError(
                    f"Document {document_id} has an invalid content hash."
                )


# --------------------------------------------------
# DOCUMENT MANIFEST
# --------------------------------------------------

@_synchronized_document_operation
def _read_manifest() -> list[dict]:
    """Read and validate document records from the manifest."""

    if not MANIFEST_PATH.exists():
        return []

    try:
        documents = json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8")
        )

        _validate_manifest_documents(documents)
        return documents

    except (json.JSONDecodeError, OSError, ValueError, TypeError) as exc:
        logger.exception(
            "Failed to read or validate document manifest."
        )

        raise DocumentManifestError(
            "The document manifest is corrupted or unreadable."
        ) from exc


@_synchronized_document_operation
def _write_manifest(documents: list[dict]) -> None:
    """Validate and atomically update the document manifest."""

    _validate_manifest_documents(documents)

    manifest_directory = MANIFEST_PATH.parent
    manifest_directory.mkdir(parents=True, exist_ok=True)

    serialized_documents = json.dumps(
        documents,
        indent=2,
        ensure_ascii=False,
    )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_directory,
            prefix=f".{MANIFEST_PATH.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            temporary_file.write(serialized_documents)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, MANIFEST_PATH)

        logger.info("Successfully updated document manifest.")

    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Failed to remove temporary manifest file: %s",
                    temporary_path,
                    exc_info=True,
                )


# --------------------------------------------------
# DUPLICATE DOCUMENT PROTECTION
# --------------------------------------------------

def _calculate_content_hash(content: bytes) -> str:
    """Return the SHA-256 fingerprint of document bytes."""

    return hashlib.sha256(content).hexdigest()


def _is_duplicate_content(
    file_content: bytes,
    documents: list[dict],
    user_id: str,
) -> bool:
    """Check for identical content belonging to the same user only."""

    incoming_hash = _calculate_content_hash(file_content)

    for document in documents:
        # Never compare against another user's or an unowned legacy document.
        if document.get("user_id") != user_id:
            continue

        existing_hash = document.get("content_hash")

        if existing_hash:
            if existing_hash == incoming_hash:
                return True
            continue

        document_id = document.get("id")
        filename = document.get("filename")

        if not document_id or not isinstance(filename, str):
            continue

        file_type = document.get("file_type")

        if file_type is None:
            file_type = Path(filename).suffix.lower().lstrip(".")

        if file_type not in {"pdf", "txt"}:
            continue

        stored_path = UPLOAD_DIR / f"{document_id}.{file_type}"

        try:
            if not stored_path.is_file():
                continue

            existing_content = stored_path.read_bytes()

            if _calculate_content_hash(existing_content) == incoming_hash:
                return True

        except OSError:
            logger.warning(
                "Could not inspect legacy document %s "
                "for duplicate content.",
                document_id,
                exc_info=True,
            )

    return False


# --------------------------------------------------
# DOCUMENT TEXT EXTRACTION
# --------------------------------------------------

def _validate_extracted_text_size(extracted_size: int) -> None:
    """Reject extracted text exceeding the configured byte limit."""

    if extracted_size > MAX_EXTRACTED_TEXT_SIZE:
        raise ValueError(
            "Extracted document text exceeds "
            "the maximum allowed size."
        )


def _extract_pages(path: Path) -> list[tuple[int | None, str]]:
    """
    Extract text from TXT and PDF documents safely.

    TXT documents use None as their page number.
    PDF pages are numbered starting from 1.
    """

    suffix = path.suffix.lower()

    if suffix == ".txt":
        content = path.read_text(encoding="utf-8-sig")

        extracted_size = len(content.encode("utf-8"))
        _validate_extracted_text_size(extracted_size)

        return [(None, content)]

    if suffix != ".pdf":
        raise ValueError("Only PDF and TXT files are supported.")

    try:
        reader = PdfReader(str(path))

        if reader.is_encrypted:
            raise ValueError(
                "Encrypted PDF documents are not supported."
            )

        page_count = len(reader.pages)

        if page_count > MAX_PDF_PAGES:
            raise ValueError(
                "PDF exceeds the maximum allowed page count."
            )

        pages = []
        extracted_size = 0

        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            extracted_size += len(page_text.encode("utf-8"))
            _validate_extracted_text_size(extracted_size)

            pages.append((page_number, page_text))

        return pages

    except ValueError:
        raise

    except Exception:
        logger.exception(
            "PDF extraction failed for %s",
            path.name,
        )

        raise ValueError(
            "The uploaded PDF could not be processed."
        ) from None


# --------------------------------------------------
# DOCUMENT INGESTION
# --------------------------------------------------

@_synchronized_document_operation
def ingest_file(
    filename: str,
    file_type: str | bytes,
    file_content: bytes | None = None,
    *,
    user_id: str,
) -> dict:
    """
    Save, process and index an uploaded document.

    Supports both call styles:

        ingest_file(filename, file_content, user_id=...)
        ingest_file(filename, file_type, file_content, user_id=...)
    """

    user_id = _validate_user_id(user_id)

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename cannot be empty.")

    reserved_name = filename.split(".", 1)[0].rstrip(" .").upper()

    if (
        filename.endswith((" ", "."))
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or any(character in '<>:"/\\|?*' for character in filename)
        or any(ord(character) < 32 for character in filename)
        or Path(filename).name != filename
        or reserved_name in WINDOWS_RESERVED_NAMES
    ):
        raise ValueError("Invalid filename.")

    safe_name = filename

    if isinstance(file_type, bytes) and file_content is None:
        file_content = file_type
        file_type = Path(safe_name).suffix.lower().lstrip(".")

    if not isinstance(file_type, str):
        raise ValueError("File type must be a string.")

    file_type = file_type.lower().lstrip(".")

    if file_type not in {"pdf", "txt"}:
        raise ValueError("Only PDF and TXT files are supported.")

    suffix = Path(safe_name).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Only PDF and TXT files are supported.")

    if suffix != f".{file_type}":
        raise ValueError("Filename extension does not match file type.")

    if not isinstance(file_content, bytes):
        raise ValueError("File content must be bytes.")

    if not file_content:
        raise ValueError("The uploaded file is empty.")

    if len(file_content) > MAX_UPLOAD_SIZE:
        raise ValueError("File exceeds the maximum upload size.")

    original_documents = _read_manifest()

    if _is_duplicate_content(
        file_content,
        original_documents,
        user_id,
    ):
        raise DuplicateDocumentError(
            "This document has already been uploaded."
        )

    content_hash = _calculate_content_hash(file_content)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    document_id = str(uuid.uuid4())
    stored_path = UPLOAD_DIR / f"{document_id}.{file_type}"

    manifest_update_attempted = False

    try:
        stored_path.write_bytes(file_content)

        pages = _extract_pages(stored_path)

        if not pages or not any(
            page_text.strip() for _, page_text in pages
        ):
            raise ValueError(
                "No readable text found in the uploaded document."
            )

        texts = []
        metadatas = []
        ids = []

        for page_number, page_text in pages:
            if not page_text.strip():
                continue

            page_chunks = split_text(
                page_text,
                CHUNK_SIZE,
                CHUNK_OVERLAP,
            )

            for chunk in page_chunks:
                chunk_index = len(texts)

                texts.append(chunk)
                ids.append(f"{document_id}_{chunk_index}")

                metadata = {
                    "document_id": document_id,
                    "filename": safe_name,
                    "chunk_index": chunk_index,
                    "user_id": user_id,
                }

                if page_number is not None:
                    metadata["page"] = page_number

                metadatas.append(metadata)

        if not texts:
            raise ValueError(
                "No readable text found in the uploaded document."
            )

        # Ownership is attached to every new Chroma chunk.
        add_chunks(
            texts,
            metadatas,
            ids,
            user_id=user_id,
        )

        document = {
            "id": document_id,
            "filename": safe_name,
            "file_type": file_type,
            "pages": len(pages),
            "chunks": len(texts),
            "content_hash": content_hash,
            "user_id": user_id,
        }

        updated_documents = [
            *original_documents,
            document,
        ]

        manifest_update_attempted = True
        _write_manifest(updated_documents)

    except Exception:
        logger.exception(
            "Document ingestion failed for %s",
            document_id,
        )

        if manifest_update_attempted:
            try:
                _write_manifest(original_documents)
            except Exception:
                logger.exception(
                    "Failed to restore manifest after ingestion "
                    "failure for document %s",
                    document_id,
                )

        try:
            from app.rag.vector_store import delete_document_chunks

            delete_document_chunks(
                document_id,
                user_id=user_id,
            )

        except Exception:
            logger.exception(
                "Failed to clean up vector chunks for document %s",
                document_id,
            )

        try:
            stored_path.unlink(missing_ok=True)
        except Exception:
            logger.exception(
                "Failed to remove uploaded file for document %s",
                document_id,
            )

        raise

    logger.info(
        "Successfully ingested document %s for user %s",
        document_id,
        user_id,
    )

    return document


# --------------------------------------------------
# LIST DOCUMENTS
# --------------------------------------------------

@_synchronized_document_operation
def list_documents(*, user_id: str) -> list[dict]:
    """Return only documents owned by the authenticated user."""

    user_id = _validate_user_id(user_id)

    documents = _read_manifest()

    return [
        document
        for document in documents
        if document.get("user_id") == user_id
    ]


# --------------------------------------------------
# DELETE DOCUMENTS WITH RECOVERY
# --------------------------------------------------

@_synchronized_document_operation
def remove_document(
    document_id: str,
    *,
    user_id: str,
) -> bool:
    """
    Remove only a document belonging to the authenticated user.

    Returns False for missing documents and documents belonging
    to another user, preventing document-existence disclosure.
    """

    user_id = _validate_user_id(user_id)

    documents = _read_manifest()

    target = next(
        (
            doc for doc in documents
            if doc["id"] == document_id
            and doc.get("user_id") == user_id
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

    file_type = target.get("file_type")

    if file_type is None:
        file_type = Path(
            target["filename"]
        ).suffix.lower().lstrip(".")

    if file_type not in {"pdf", "txt"}:
        raise DocumentManifestError(
            f"Document {document_id} has an unsupported file type."
        )

    stored_path = UPLOAD_DIR / f"{document_id}.{file_type}"

    original_file = (
        stored_path.read_bytes()
        if stored_path.exists()
        else None
    )

    # Retrieve only this user's chunks for rollback.
    original_chunks = get_document_chunks(
        document_id,
        user_id=user_id,
    )

    updated_documents = [
        doc for doc in documents
        if not (
            doc["id"] == document_id
            and doc.get("user_id") == user_id
        )
    ]

    _write_manifest(updated_documents)

    try:
        stored_path.unlink(missing_ok=True)

        delete_document_chunks(
            document_id,
            user_id=user_id,
        )

    except Exception:
        logger.exception(
            "Document deletion failed for %s. "
            "Attempting recovery.",
            document_id,
        )

        try:
            if (
                original_file is not None
                and not stored_path.exists()
            ):
                stored_path.write_bytes(original_file)

        except Exception:
            logger.exception(
                "Failed to restore uploaded file for %s",
                document_id,
            )

        try:
            _write_manifest(documents)
        except Exception:
            logger.exception(
                "Failed to restore manifest for %s",
                document_id,
            )

        try:
            restore_document_chunks(
                original_chunks,
                user_id=user_id,
            )
        except Exception:
            logger.exception(
                "Failed to restore vector chunks for %s",
                document_id,
            )

        raise

    logger.info(
        "Successfully removed document %s for user %s",
        document_id,
        user_id,
    )

    return True
