
import pytest

from app.services import document_service


def setup_test_storage(monkeypatch, tmp_path):
    """Give each test its own temporary storage."""
    upload_dir = tmp_path / "uploads"
    storage_dir = tmp_path / "storage"

    monkeypatch.setattr(document_service, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(document_service, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(
        document_service,
        "MANIFEST_PATH",
        storage_dir / "documents.json",
    )

    return upload_dir


def test_extract_text_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello DocuMind AI!", encoding="utf-8")

    pages = document_service._extract_pages(file_path)

    assert pages == [(None, "Hello DocuMind AI!")]


def test_unsupported_file_is_rejected():
    with pytest.raises(ValueError, match="Only PDF and TXT"):
        document_service.ingest_file("image.png", b"some content")


def test_empty_upload_is_rejected():
    with pytest.raises(ValueError, match="uploaded file is empty"):
        document_service.ingest_file("sample.txt", b"")


def test_upload_size_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(document_service, "MAX_UPLOAD_SIZE", 4)

    with pytest.raises(ValueError, match="File exceeds"):
        document_service.ingest_file("sample.txt", b"12345")


def test_successful_document_ingestion(monkeypatch, tmp_path):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    captured = {}

    monkeypatch.setattr(
        document_service,
        "split_text",
        lambda text, size, overlap: ["First chunk", "Second chunk"],
    )

    def fake_add_chunks(texts, metadatas, ids):
        captured["texts"] = texts
        captured["metadatas"] = metadatas
        captured["ids"] = ids

    monkeypatch.setattr(document_service, "add_chunks", fake_add_chunks)

    result = document_service.ingest_file(
        "sample.txt",
        b"This is a sample document.",
    )

    assert result["filename"] == "sample.txt"
    assert result["file_type"] == "txt"
    assert result["pages"] == 1
    assert result["chunks"] == 2

    assert captured["texts"] == ["First chunk", "Second chunk"]
    assert len(captured["metadatas"]) == 2
    assert len(captured["ids"]) == 2

    assert (upload_dir / f'{result["id"]}.txt').exists()

    documents = document_service.list_documents()
    assert len(documents) == 1
    assert documents[0]["id"] == result["id"]


def test_document_without_readable_text_is_rejected(
    monkeypatch, tmp_path
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    monkeypatch.setattr(
        document_service,
        "split_text",
        lambda text, size, overlap: [],
    )

    with pytest.raises(ValueError, match="No readable text"):
        document_service.ingest_file("empty.txt", b"   ")

    assert list(upload_dir.iterdir()) == []


def test_failed_manifest_write_rolls_back_document_and_chunks(
    monkeypatch, tmp_path
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    deleted_documents = []

    monkeypatch.setattr(
        document_service,
        "split_text",
        lambda text, size, overlap: ["First chunk"],
    )

    def fake_add_chunks(texts, metadatas, ids):
        assert texts == ["First chunk"]

    def fake_delete_chunks(document_id):
        deleted_documents.append(document_id)

    def fail_manifest_write(documents):
        raise OSError("Simulated manifest write failure")

    monkeypatch.setattr(
        document_service,
        "add_chunks",
        fake_add_chunks,
    )

    monkeypatch.setattr(
        "app.rag.vector_store.delete_document_chunks",
        fake_delete_chunks,
    )

    monkeypatch.setattr(
        document_service,
        "_write_manifest",
        fail_manifest_write,
    )

    with pytest.raises(OSError, match="Simulated manifest write failure"):
        document_service.ingest_file(
            "sample.txt",
            b"This is a sample document.",
        )

    assert len(deleted_documents) == 1
    assert list(upload_dir.iterdir()) == []
    assert document_service.list_documents() == []


def test_failed_vector_cleanup_still_removes_uploaded_file(
    monkeypatch, tmp_path
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    deletion_attempts = []

    monkeypatch.setattr(
        document_service,
        "split_text",
        lambda text, size, overlap: ["First chunk"],
    )

    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids: None,
    )

    def fail_vector_deletion(document_id):
        deletion_attempts.append(document_id)
        raise RuntimeError("Simulated vector deletion failure")

    def fail_manifest_write(documents):
        raise OSError("Simulated manifest write failure")

    monkeypatch.setattr(
        "app.rag.vector_store.delete_document_chunks",
        fail_vector_deletion,
    )

    monkeypatch.setattr(
        document_service,
        "_write_manifest",
        fail_manifest_write,
    )

    with pytest.raises(
        OSError,
        match="Simulated manifest write failure",
    ):
        document_service.ingest_file(
            "sample.txt",
            b"This is a sample document.",
        )

    assert len(deletion_attempts) == 1
    assert list(upload_dir.iterdir()) == []
    assert document_service.list_documents() == []


def test_failed_manifest_write_preserves_document_during_deletion(
    monkeypatch, tmp_path
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    # Create the temporary upload directory.
    upload_dir.mkdir(parents=True, exist_ok=True)

    document = {
        "id": "test-document-123",
        "filename": "sample.txt",
        "file_type": "txt",
        "pages": 1,
        "chunks": 1,
    }

    # Create a sample uploaded file.
    stored_file = upload_dir / "test-document-123.txt"
    stored_file.write_text("Sample content", encoding="utf-8")

    # Create the initial manifest.
    document_service._write_manifest([document])

    deletion_attempts = []

    def fake_delete_chunks(document_id):
        deletion_attempts.append(document_id)

    def fail_manifest_write(documents):
        raise OSError("Simulated manifest write failure")

    monkeypatch.setattr(
        "app.rag.vector_store.delete_document_chunks",
        fake_delete_chunks,
    )

    monkeypatch.setattr(
        document_service,
        "_write_manifest",
        fail_manifest_write,
    )

    with pytest.raises(
        OSError,
        match="Simulated manifest write failure",
    ):
        document_service.remove_document("test-document-123")

    assert stored_file.exists()
    assert document_service.list_documents() == [document]
    assert deletion_attempts == []

def test_failed_file_deletion_preserves_document_and_vectors(
    monkeypatch, tmp_path
):
    from pathlib import Path

    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    document = {
        "id": "test-document-456",
        "filename": "sample.txt",
        "file_type": "txt",
        "pages": 1,
        "chunks": 1,
    }

    stored_file = upload_dir / "test-document-456.txt"
    stored_file.write_text("Sample content", encoding="utf-8")

    document_service._write_manifest([document])

    deletion_attempts = []

    def fake_delete_chunks(document_id):
        deletion_attempts.append(document_id)

    original_unlink = Path.unlink

    def fail_file_deletion(self, *args, **kwargs):
        if self == stored_file:
            raise OSError("Simulated file deletion failure")

        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(
        "app.rag.vector_store.delete_document_chunks",
        fake_delete_chunks,
    )

    monkeypatch.setattr(
        Path,
        "unlink",
        fail_file_deletion,
    )

    with pytest.raises(
        OSError,
        match="Simulated file deletion failure",
    ):
        document_service.remove_document("test-document-456")

    assert stored_file.exists()
    assert document_service.list_documents() == [document]
    assert deletion_attempts == []

def test_vector_deletion_failure_restores_document_and_original_chunks(
    monkeypatch, tmp_path
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    document = {
        "id": "recovery-document-789",
        "filename": "recovery.txt",
        "file_type": "txt",
        "pages": 1,
        "chunks": 2,
    }

    original_content = b"Original document content."

    stored_file = upload_dir / "recovery-document-789.txt"
    stored_file.write_bytes(original_content)

    document_service._write_manifest([document])

    original_chunks = [
        {
            "id": "recovery-document-789-0-0",
            "text": "First original chunk",
            "metadata": {
                "document_id": "recovery-document-789",
                "page": 0,
                "chunk_index": 0,
            },
            "embedding": [0.1, 0.2],
            "distance": None,
        },
        {
            "id": "recovery-document-789-0-1",
            "text": "Second original chunk",
            "metadata": {
                "document_id": "recovery-document-789",
                "page": 0,
                "chunk_index": 1,
            },
            "embedding": [0.3, 0.4],
            "distance": None,
        },
    ]

    restored_chunks = []
    deletion_attempts = []

    monkeypatch.setattr(
        "app.rag.vector_store.get_document_chunks",
        lambda document_id: original_chunks,
    )

    def fail_vector_deletion(document_id):
        deletion_attempts.append(document_id)
        raise RuntimeError("Simulated vector deletion failure")

    def capture_restored_chunks(chunks):
        restored_chunks.extend(chunks)

    monkeypatch.setattr(
        "app.rag.vector_store.delete_document_chunks",
        fail_vector_deletion,
    )

    monkeypatch.setattr(
        "app.rag.vector_store.restore_document_chunks",
        capture_restored_chunks,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated vector deletion failure",
    ):
        document_service.remove_document(
            "recovery-document-789"
        )

    # The original uploaded file must be restored.
    assert stored_file.exists()
    assert stored_file.read_bytes() == original_content

    # The original manifest entry must be restored.
    assert document_service.list_documents() == [document]

    # The vector deletion must have been attempted.
    assert deletion_attempts == ["recovery-document-789"]

    # Both original chunks must be restored with their original IDs.
    assert [chunk["id"] for chunk in restored_chunks] == [
        "recovery-document-789-0-0",
        "recovery-document-789-0-1",
    ]

    # Original text, metadata and embeddings must survive.
    assert restored_chunks == original_chunks
