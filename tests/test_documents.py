import os

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from app.services import document_service


TEST_USER_ID = "00000000-0000-4000-8000-000000000001"
OTHER_USER_ID = "00000000-0000-4000-8000-000000000002"

DOC_ID_1 = "11111111111141118111111111111111"
DOC_ID_2 = "22222222222242228222222222222222"
DOC_ID_3 = "33333333333343338333333333333333"
DOC_ID_4 = "44444444444444448444444444444444"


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


def fake_split_text(text, *, chunk_size, overlap):
    return ["Sample chunk"]


# --------------------------------------------------
# DOCUMENT EXTRACTION TESTS
# --------------------------------------------------

def test_extract_text_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello DocuMind AI!", encoding="utf-8")

    text, page_count = document_service._extract_text_from_txt(file_path)

    assert text == "Hello DocuMind AI!"
    assert page_count == 1


def test_txt_extracted_text_size_limit_is_enforced(monkeypatch, tmp_path):
    monkeypatch.setattr(
        document_service,
        "MAX_EXTRACTED_TEXT_SIZE",
        5,
    )

    file_path = tmp_path / "large.txt"
    file_path.write_text("123456", encoding="utf-8")

    with pytest.raises(ValueError, match="maximum allowed size"):
        document_service._extract_text_from_txt(file_path)


def test_pdf_page_limit_is_enforced(monkeypatch, tmp_path):
    class FakeReader:
        is_encrypted = False
        pages = [object(), object(), object()]

    monkeypatch.setattr(document_service, "MAX_PDF_PAGES", 2)
    monkeypatch.setattr(
        document_service,
        "PdfReader",
        lambda file_obj: FakeReader(),
    )

    file_path = tmp_path / "large.pdf"
    file_path.write_bytes(b"fake pdf")

    with pytest.raises(ValueError, match="maximum of 2 pages"):
        document_service._extract_text_from_pdf(file_path)


def test_pdf_extracted_text_size_limit_is_enforced(monkeypatch, tmp_path):
    class FakePage:
        def extract_text(self):
            return "123456"

    class FakeReader:
        is_encrypted = False
        pages = [FakePage()]

    monkeypatch.setattr(
        document_service,
        "MAX_EXTRACTED_TEXT_SIZE",
        5,
    )
    monkeypatch.setattr(
        document_service,
        "PdfReader",
        lambda file_obj: FakeReader(),
    )

    file_path = tmp_path / "large.pdf"
    file_path.write_bytes(b"fake pdf")

    with pytest.raises(ValueError, match="maximum allowed size"):
        document_service._extract_text_from_pdf(file_path)


def test_encrypted_pdf_is_rejected(monkeypatch, tmp_path):
    class FakeReader:
        is_encrypted = True
        pages = []

    monkeypatch.setattr(
        document_service,
        "PdfReader",
        lambda file_obj: FakeReader(),
    )

    file_path = tmp_path / "encrypted.pdf"
    file_path.write_bytes(b"fake pdf")

    with pytest.raises(ValueError, match="Password-protected"):
        document_service._extract_text_from_pdf(file_path)


def test_malformed_pdf_returns_safe_error(monkeypatch, tmp_path):
    def fail_reader(file_obj):
        raise RuntimeError("Internal parser details")

    monkeypatch.setattr(
        document_service,
        "PdfReader",
        fail_reader,
    )

    file_path = tmp_path / "malformed.pdf"
    file_path.write_bytes(b"not a real PDF")

    with pytest.raises(
        ValueError,
        match="Unable to read or extract text from the PDF",
    ) as error:
        document_service._extract_text_from_pdf(file_path)

    assert "Internal parser details" not in str(error.value)


def test_pdf_within_limits_is_extracted(monkeypatch, tmp_path):
    class FakePage:
        def extract_text(self):
            return "Safe PDF content"

    class FakeReader:
        is_encrypted = False
        pages = [FakePage()]

    monkeypatch.setattr(
        document_service,
        "PdfReader",
        lambda file_obj: FakeReader(),
    )

    file_path = tmp_path / "valid.pdf"
    file_path.write_bytes(b"fake pdf")

    text, page_count = document_service._extract_text_from_pdf(file_path)

    assert text == "Safe PDF content"
    assert page_count == 1


# --------------------------------------------------
# BASIC DOCUMENT INGESTION TESTS
# --------------------------------------------------

def test_unsupported_file_is_rejected():
    with pytest.raises(ValueError, match="Only TXT and PDF"):
        document_service.ingest_file(
            "image.png",
            b"some content",
            user_id=TEST_USER_ID,
        )


def test_empty_upload_is_rejected():
    with pytest.raises(ValueError, match="uploaded file is empty"):
        document_service.ingest_file(
            "sample.txt",
            b"",
            user_id=TEST_USER_ID,
        )


def test_upload_size_limit_is_enforced(monkeypatch):
    monkeypatch.setattr(document_service, "MAX_UPLOAD_SIZE", 4)

    with pytest.raises(ValueError, match="File exceeds"):
        document_service.ingest_file(
            "sample.txt",
            b"12345",
            user_id=TEST_USER_ID,
        )


def test_successful_document_ingestion(monkeypatch, tmp_path):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    captured = {}

    monkeypatch.setattr(
        document_service,
        "split_text",
        lambda text, *, chunk_size, overlap: [
            "First chunk",
            "Second chunk",
        ],
    )

    def fake_add_chunks(texts, metadatas, ids, *, user_id):
        captured["texts"] = texts
        captured["metadatas"] = metadatas
        captured["ids"] = ids
        captured["user_id"] = user_id

    monkeypatch.setattr(
        document_service,
        "add_chunks",
        fake_add_chunks,
    )

    result = document_service.ingest_file(
        "sample.txt",
        b"This is a sample document.",
        user_id=TEST_USER_ID,
    )

    assert result["filename"] == "sample.txt"
    assert result["file_type"] == "txt"
    assert result["pages"] == 1
    assert result["chunks"] == 2
    assert result["user_id"] == TEST_USER_ID
    assert len(result["sha256"]) == 64

    assert captured["texts"] == ["First chunk", "Second chunk"]
    assert len(captured["metadatas"]) == 2
    assert len(captured["ids"]) == 2
    assert captured["user_id"] == TEST_USER_ID

    assert (upload_dir / f'{result["id"]}.txt').exists()

    documents = document_service.list_documents(user_id=TEST_USER_ID)

    assert len(documents) == 1
    assert documents[0]["id"] == result["id"]


def test_document_without_readable_text_is_rejected(monkeypatch, tmp_path):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="no readable text"):
        document_service.ingest_file(
            "empty.txt",
            b"   ",
            user_id=TEST_USER_ID,
        )

    assert not upload_dir.exists() or list(upload_dir.iterdir()) == []


# --------------------------------------------------
# DOCUMENT INGESTION ROLLBACK TESTS
# --------------------------------------------------

def test_failed_manifest_write_rolls_back_document_and_chunks(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    deleted_documents = []

    monkeypatch.setattr(
        document_service,
        "split_text",
        fake_split_text,
    )

    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids, *, user_id: None,
    )

    def fake_delete_chunks(document_id, *, user_id=None):
        deleted_documents.append(document_id)

    def fail_manifest_write(documents):
        raise OSError("Simulated manifest write failure")

    monkeypatch.setattr(
        document_service,
        "delete_document_chunks",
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
            user_id=TEST_USER_ID,
        )

    assert len(deleted_documents) == 1
    assert list(upload_dir.iterdir()) == []
    assert document_service.list_documents(user_id=TEST_USER_ID) == []


def test_failed_vector_cleanup_still_removes_uploaded_file(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    deletion_attempts = []

    monkeypatch.setattr(
        document_service,
        "split_text",
        fake_split_text,
    )
    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids, *, user_id: None,
    )

    def fail_vector_deletion(document_id, *, user_id=None):
        deletion_attempts.append(document_id)
        raise RuntimeError("Simulated vector deletion failure")

    def fail_manifest_write(documents):
        raise OSError("Simulated manifest write failure")

    monkeypatch.setattr(
        document_service,
        "delete_document_chunks",
        fail_vector_deletion,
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
            user_id=TEST_USER_ID,
        )

    assert len(deletion_attempts) == 1
    assert list(upload_dir.iterdir()) == []
    assert document_service.list_documents(user_id=TEST_USER_ID) == []


# --------------------------------------------------
# DOCUMENT DELETION ROLLBACK TESTS
# --------------------------------------------------

def test_failed_manifest_write_preserves_document_during_deletion(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    document = {
        "id": DOC_ID_1,
        "user_id": TEST_USER_ID,
        "filename": "sample.txt",
        "file_type": "txt",
        "pages": 1,
        "chunks": 1,
    }

    stored_file = upload_dir / f"{DOC_ID_1}.txt"
    stored_file.write_text("Sample content", encoding="utf-8")

    document_service._write_manifest([document])

    deletion_attempts = []

    def fake_delete_chunks(document_id, *, user_id=None):
        deletion_attempts.append(document_id)

    def fail_manifest_write(documents):
        raise OSError("Simulated manifest write failure")

    monkeypatch.setattr(
        document_service,
        "delete_document_chunks",
        fake_delete_chunks,
    )
    monkeypatch.setattr(
        document_service,
        "_write_manifest",
        fail_manifest_write,
    )

    with pytest.raises(OSError, match="Simulated manifest write failure"):
        document_service.remove_document(
            DOC_ID_1,
            user_id=TEST_USER_ID,
        )

    assert stored_file.exists()
    assert document_service.list_documents(user_id=TEST_USER_ID) == [document]
    assert deletion_attempts == []


def test_failed_file_deletion_preserves_document_and_vectors(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    document = {
        "id": DOC_ID_2,
        "user_id": TEST_USER_ID,
        "filename": "sample.txt",
        "file_type": "txt",
        "pages": 1,
        "chunks": 1,
    }

    stored_file = upload_dir / f"{DOC_ID_2}.txt"
    stored_file.write_text("Sample content", encoding="utf-8")

    document_service._write_manifest([document])

    deletion_attempts = []
    original_unlink = document_service.os.unlink

    def fake_delete_chunks(document_id, *, user_id=None):
        deletion_attempts.append(document_id)

    def fail_file_deletion(path, *args, **kwargs):
        if (
            isinstance(path, (str, bytes, Path))
            and Path(path).name == stored_file.name
        ):
            raise OSError("Simulated file deletion failure")

        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(
        document_service,
        "delete_document_chunks",
        fake_delete_chunks,
    )
    monkeypatch.setattr(
        document_service.os,
        "unlink",
        fail_file_deletion,
    )

    with pytest.raises(OSError, match="Simulated file deletion failure"):
        document_service.remove_document(
            DOC_ID_2,
            user_id=TEST_USER_ID,
        )

    assert stored_file.exists()
    assert document_service.list_documents(user_id=TEST_USER_ID) == [document]
    assert deletion_attempts == []


def test_vector_deletion_failure_restores_document_and_original_chunks(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    document = {
        "id": DOC_ID_3,
        "user_id": TEST_USER_ID,
        "filename": "recovery.txt",
        "file_type": "txt",
        "pages": 1,
        "chunks": 2,
    }

    original_content = b"Original document content."

    stored_file = upload_dir / f"{DOC_ID_3}.txt"
    stored_file.write_bytes(original_content)

    document_service._write_manifest([document])

    original_chunks = [
        {
            "id": f"{DOC_ID_3}_0",
            "text": "First original chunk",
            "metadata": {
                "document_id": DOC_ID_3,
                "user_id": TEST_USER_ID,
                "page": 0,
                "chunk_index": 0,
            },
            "embedding": [0.1, 0.2],
            "distance": None,
        },
        {
            "id": f"{DOC_ID_3}_1",
            "text": "Second original chunk",
            "metadata": {
                "document_id": DOC_ID_3,
                "user_id": TEST_USER_ID,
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
        document_service,
        "get_document_chunks",
        lambda document_id, *, user_id=None: original_chunks,
    )

    def fail_vector_deletion(document_id, *, user_id=None):
        deletion_attempts.append(document_id)
        raise RuntimeError("Simulated vector deletion failure")

    def capture_restored_chunks(chunks, *, user_id=None):
        restored_chunks.extend(chunks)

    monkeypatch.setattr(
        document_service,
        "delete_document_chunks",
        fail_vector_deletion,
    )
    monkeypatch.setattr(
        document_service,
        "restore_document_chunks",
        capture_restored_chunks,
    )

    with pytest.raises(RuntimeError, match="Simulated vector deletion failure"):
        document_service.remove_document(
            DOC_ID_3,
            user_id=TEST_USER_ID,
        )

    assert stored_file.exists()
    assert stored_file.read_bytes() == original_content
    assert document_service.list_documents(user_id=TEST_USER_ID) == [document]
    assert deletion_attempts == [DOC_ID_3]

    assert [chunk["id"] for chunk in restored_chunks] == [
        f"{DOC_ID_3}_0",
        f"{DOC_ID_3}_1",
    ]
    assert restored_chunks == original_chunks


# --------------------------------------------------
# DUPLICATE DOCUMENT TESTS
# --------------------------------------------------

def test_duplicate_content_is_rejected_even_with_different_filename(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    add_attempts = []

    monkeypatch.setattr(
        document_service,
        "split_text",
        fake_split_text,
    )
    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids, *, user_id: add_attempts.append(ids),
    )

    content = b"This is the same document content."

    first_document = document_service.ingest_file(
        "original.txt",
        content,
        user_id=TEST_USER_ID,
    )

    with pytest.raises(ValueError, match="already uploaded"):
        document_service.ingest_file(
            "renamed-copy.txt",
            content,
            user_id=TEST_USER_ID,
        )

    documents = document_service.list_documents(user_id=TEST_USER_ID)

    assert len(documents) == 1
    assert documents[0]["id"] == first_document["id"]
    assert len(add_attempts) == 1
    assert len(list(upload_dir.iterdir())) == 1


def test_duplicate_content_with_same_filename_is_rejected(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    monkeypatch.setattr(document_service, "split_text", fake_split_text)
    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids, *, user_id: None,
    )

    content = b"Repeated document content."

    document_service.ingest_file(
        "report.txt",
        content,
        user_id=TEST_USER_ID,
    )

    with pytest.raises(ValueError, match="already uploaded"):
        document_service.ingest_file(
            "report.txt",
            content,
            user_id=TEST_USER_ID,
        )

    assert len(document_service.list_documents(user_id=TEST_USER_ID)) == 1


def test_different_content_with_same_filename_is_allowed(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    monkeypatch.setattr(document_service, "split_text", fake_split_text)
    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids, *, user_id: None,
    )

    first_document = document_service.ingest_file(
        "report.txt",
        b"First version of the report.",
        user_id=TEST_USER_ID,
    )

    second_document = document_service.ingest_file(
        "report.txt",
        b"Second version of the report.",
        user_id=TEST_USER_ID,
    )

    assert first_document["id"] != second_document["id"]

    documents = document_service.list_documents(user_id=TEST_USER_ID)

    assert len(documents) == 2
    assert documents[0]["sha256"] != documents[1]["sha256"]


def test_duplicate_legacy_document_without_hash_is_rejected(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    legacy_document = {
        "id": DOC_ID_1,
        "user_id": TEST_USER_ID,
        "filename": "old-report.txt",
        "file_type": "txt",
        "pages": 1,
        "chunks": 1,
    }

    original_content = b"Previously uploaded legacy content."

    stored_file = upload_dir / f"{DOC_ID_1}.txt"
    stored_file.write_bytes(original_content)

    document_service._write_manifest([legacy_document])

    split_attempts = []
    embedding_attempts = []

    monkeypatch.setattr(
        document_service,
        "split_text",
        lambda text, *, chunk_size, overlap: split_attempts.append(text),
    )
    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids, *, user_id: embedding_attempts.append(ids),
    )

    with pytest.raises(ValueError, match="already uploaded"):
        document_service.ingest_file(
            "new-name.txt",
            original_content,
            user_id=TEST_USER_ID,
        )

    assert document_service.list_documents(user_id=TEST_USER_ID) == [
        legacy_document
    ]
    assert split_attempts == []
    assert embedding_attempts == []
    assert list(upload_dir.iterdir()) == [stored_file]


def test_duplicate_legacy_document_without_file_type_is_rejected(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    legacy_document = {
        "id": DOC_ID_2,
        "user_id": TEST_USER_ID,
        "filename": "old-report.txt",
    }

    original_content = b"Legacy document without file type."

    stored_file = upload_dir / f"{DOC_ID_2}.txt"
    stored_file.write_bytes(original_content)

    document_service._write_manifest([legacy_document])

    documents = document_service.list_documents(user_id=TEST_USER_ID)

    assert documents == [legacy_document]

    assert document_service._is_duplicate_content(
        original_content,
        documents,
        user_id=TEST_USER_ID,
    ) is True


def test_legacy_document_without_file_type_can_be_deleted(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    legacy_document = {
        "id": DOC_ID_3,
        "user_id": TEST_USER_ID,
        "filename": "old-report.txt",
    }

    stored_file = upload_dir / f"{DOC_ID_3}.txt"
    stored_file.write_text("Legacy document content.", encoding="utf-8")

    document_service._write_manifest([legacy_document])

    deletion_attempts = []

    monkeypatch.setattr(
        document_service,
        "get_document_chunks",
        lambda document_id, *, user_id=None: [],
    )

    def fake_delete_chunks(document_id, *, user_id=None):
        deletion_attempts.append(document_id)

    monkeypatch.setattr(
        document_service,
        "delete_document_chunks",
        fake_delete_chunks,
    )

    result = document_service.remove_document(
        DOC_ID_3,
        user_id=TEST_USER_ID,
    )

    assert result is True
    assert not stored_file.exists()
    assert document_service.list_documents(user_id=TEST_USER_ID) == []
    assert deletion_attempts == [DOC_ID_3]


# --------------------------------------------------
# MULTI-USER DOCUMENT OWNERSHIP TESTS
# --------------------------------------------------

def test_list_documents_returns_only_current_users_documents(monkeypatch):
    documents = [
        {
            "id": DOC_ID_1,
            "user_id": TEST_USER_ID,
            "filename": "user-one.txt",
        },
        {
            "id": DOC_ID_2,
            "user_id": OTHER_USER_ID,
            "filename": "user-two.txt",
        },
    ]

    monkeypatch.setattr(
        document_service,
        "_read_manifest",
        lambda: documents,
    )

    result = document_service.list_documents(user_id=TEST_USER_ID)

    assert len(result) == 1
    assert result[0]["id"] == DOC_ID_1
    assert result[0]["user_id"] == TEST_USER_ID


def test_user_cannot_delete_another_users_document(monkeypatch):
    documents = [
        {
            "id": DOC_ID_1,
            "user_id": OTHER_USER_ID,
            "filename": "private.txt",
        },
    ]

    monkeypatch.setattr(
        document_service,
        "_read_manifest",
        lambda: documents,
    )

    result = document_service.remove_document(
        DOC_ID_1,
        user_id=TEST_USER_ID,
    )

    assert result is False


def test_users_can_upload_identical_content_independently(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    monkeypatch.setattr(document_service, "split_text", fake_split_text)

    add_attempts = []

    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids, *, user_id: add_attempts.append(user_id),
    )

    content = b"Identical content uploaded by two different users."

    first_document = document_service.ingest_file(
        "shared.txt",
        content,
        user_id=TEST_USER_ID,
    )

    second_document = document_service.ingest_file(
        "shared.txt",
        content,
        user_id=OTHER_USER_ID,
    )

    assert first_document["id"] != second_document["id"]

    first_user_documents = document_service.list_documents(
        user_id=TEST_USER_ID
    )
    second_user_documents = document_service.list_documents(
        user_id=OTHER_USER_ID
    )

    assert len(first_user_documents) == 1
    assert len(second_user_documents) == 1

    assert first_user_documents[0]["id"] == first_document["id"]
    assert second_user_documents[0]["id"] == second_document["id"]

    assert add_attempts == [TEST_USER_ID, OTHER_USER_ID]
    assert len(list(upload_dir.iterdir())) == 2


# --------------------------------------------------
# API UPLOAD TESTS
# --------------------------------------------------

def test_duplicate_upload_returns_http_409(
    monkeypatch,
    authenticated_client,
):
    from app.api.routes import documents as documents_route

    def reject_duplicate(filename, content, *, user_id):
        raise document_service.DuplicateDocumentError(
            "This document has already been uploaded."
        )

    monkeypatch.setattr(
        documents_route,
        "ingest_file",
        reject_duplicate,
    )

    response = authenticated_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "duplicate.txt",
                b"Duplicate document content.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": "This document has already been uploaded."
    }


def test_invalid_document_upload_returns_http_400(
    monkeypatch,
    authenticated_client,
):
    from app.api.routes import documents as documents_route

    def reject_invalid_document(filename, content, *, user_id):
        raise ValueError("Invalid document content.")

    monkeypatch.setattr(
        documents_route,
        "ingest_file",
        reject_invalid_document,
    )

    response = authenticated_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "invalid.txt",
                b"Invalid document content.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Invalid document content."
    }


# --------------------------------------------------
# CONCURRENT UPLOAD TESTS
# --------------------------------------------------

def test_concurrent_duplicate_uploads_only_store_one_document(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    content = b"Concurrent duplicate upload content."
    worker_count = 5
    barrier = Barrier(worker_count)
    embedding_attempts = []

    monkeypatch.setattr(document_service, "split_text", fake_split_text)
    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids, *, user_id: embedding_attempts.append(ids),
    )

    def upload_document():
        barrier.wait(timeout=10)

        try:
            return document_service.ingest_file(
                "concurrent.txt",
                content,
                user_id=TEST_USER_ID,
            )
        except document_service.DuplicateDocumentError:
            return "duplicate"

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = list(
            executor.map(
                lambda _: upload_document(),
                range(worker_count),
            )
        )

    successful_uploads = [
        result for result in results if isinstance(result, dict)
    ]
    rejected_uploads = [
        result for result in results if result == "duplicate"
    ]

    assert len(successful_uploads) == 1
    assert len(rejected_uploads) == worker_count - 1
    assert len(document_service.list_documents(user_id=TEST_USER_ID)) == 1
    assert len(embedding_attempts) == 1
    assert len(list(upload_dir.iterdir())) == 1


# --------------------------------------------------
# MANIFEST ATOMICITY TESTS
# --------------------------------------------------

def test_write_manifest_atomically_creates_valid_manifest(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    documents = [
        {"id": DOC_ID_1, "filename": "report.txt"}
    ]

    document_service._write_manifest(documents)

    assert document_service._read_manifest() == documents


def test_failed_atomic_manifest_replace_preserves_original_manifest(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    original = [
        {"id": DOC_ID_1, "filename": "original.txt"}
    ]
    updated = [
        {"id": DOC_ID_2, "filename": "updated.txt"}
    ]

    document_service._write_manifest(original)

    def fail_rename(source, destination, **kwargs):
        raise OSError("Simulated atomic replacement failure")

    monkeypatch.setattr(document_service.os, "rename", fail_rename)

    with pytest.raises(OSError, match="Simulated atomic replacement failure"):
        document_service._write_manifest(updated)

    assert document_service._read_manifest() == original


def test_corrupted_manifest_raises_document_manifest_error(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    document_service.MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    document_service.MANIFEST_PATH.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(document_service.DocumentManifestError):
        document_service._read_manifest()


# --------------------------------------------------
# DOCUMENT MANIFEST VALIDATION TESTS
# --------------------------------------------------

INVALID_MANIFEST_DOCUMENTS = [
    [{"id": "", "filename": "report.txt"}],
    [{"id": "../escape", "filename": "report.txt"}],
    [{"id": "bad id", "filename": "report.txt"}],
    [{"id": 123, "filename": "report.txt"}],

    [{"id": "CON", "filename": "report.txt"}],
    [{"id": "PRN", "filename": "report.txt"}],
    [{"id": "AUX", "filename": "report.txt"}],
    [{"id": "NUL", "filename": "report.txt"}],
    [{"id": "COM1", "filename": "report.txt"}],
    [{"id": "COM9", "filename": "report.txt"}],
    [{"id": "LPT1", "filename": "report.txt"}],
    [{"id": "LPT9", "filename": "report.txt"}],

    [
        {"id": DOC_ID_1, "filename": "first.txt"},
        {"id": DOC_ID_1, "filename": "second.txt"},
    ],

    [{"id": DOC_ID_1, "filename": ""}],
    [{"id": DOC_ID_1, "filename": "../report.txt"}],
    [{"id": DOC_ID_1, "filename": "..\\report.txt"}],
    [{"id": DOC_ID_1, "filename": "report.exe"}],
    [{"id": DOC_ID_1, "filename": "report?.txt"}],
    [{"id": DOC_ID_1, "filename": "CON.txt"}],
    [{"id": DOC_ID_1, "filename": "NUL.pdf"}],
    [{"id": DOC_ID_1, "filename": "PRN.txt"}],
    [{"id": DOC_ID_1, "filename": "AUX.pdf"}],
    [{"id": DOC_ID_1, "filename": "COM1.txt"}],
    [{"id": DOC_ID_1, "filename": "LPT1.pdf"}],
    [{"id": DOC_ID_1, "filename": "report.txt."}],

    [
        {
            "id": DOC_ID_1,
            "filename": "report.txt",
            "file_type": "exe",
        }
    ],
    [
        {
            "id": DOC_ID_1,
            "filename": "report.pdf",
            "file_type": "txt",
        }
    ],

    [{"id": DOC_ID_1, "filename": "report.txt", "pages": 0}],
    [{"id": DOC_ID_1, "filename": "report.txt", "pages": -1}],
    [{"id": DOC_ID_1, "filename": "report.txt", "pages": True}],
    [{"id": DOC_ID_1, "filename": "report.txt", "pages": 1.5}],

    [{"id": DOC_ID_1, "filename": "report.txt", "chunks": 0}],
    [{"id": DOC_ID_1, "filename": "report.txt", "chunks": False}],
    [{"id": DOC_ID_1, "filename": "report.txt", "chunks": "5"}],

    [
        {
            "id": DOC_ID_1,
            "filename": "report.txt",
            "sha256": "A" * 64,
        }
    ],
    [
        {
            "id": DOC_ID_1,
            "filename": "report.txt",
            "sha256": "g" * 64,
        }
    ],
    [
        {
            "id": DOC_ID_1,
            "filename": "report.txt",
            "sha256": "a" * 63,
        }
    ],
    [
        {
            "id": DOC_ID_1,
            "filename": "report.txt",
            "sha256": "a" * 65,
        }
    ],
    [
        {
            "id": DOC_ID_1,
            "filename": "report.txt",
            "sha256": 123,
        }
    ],
]


@pytest.mark.parametrize("documents", INVALID_MANIFEST_DOCUMENTS)
def test_write_manifest_rejects_invalid_documents(
    monkeypatch,
    tmp_path,
    documents,
):
    setup_test_storage(monkeypatch, tmp_path)

    with pytest.raises(document_service.DocumentManifestError):
        document_service._write_manifest(documents)

    assert not document_service.MANIFEST_PATH.exists()


@pytest.mark.parametrize("documents", INVALID_MANIFEST_DOCUMENTS)
def test_read_manifest_rejects_invalid_documents(
    monkeypatch,
    tmp_path,
    documents,
):
    setup_test_storage(monkeypatch, tmp_path)

    document_service.MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    document_service.MANIFEST_PATH.write_text(
        document_service.json.dumps(documents),
        encoding="utf-8",
    )

    with pytest.raises(document_service.DocumentManifestError):
        document_service._read_manifest()


def test_manifest_validation_accepts_legacy_document(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    documents = [
        {
            "id": DOC_ID_1,
            "filename": "report.txt",
        }
    ]

    document_service._write_manifest(documents)

    assert document_service._read_manifest() == documents


def test_manifest_validation_accepts_complete_document(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    documents = [
        {
            "id": DOC_ID_1,
            "filename": "report.pdf",
            "file_type": "pdf",
            "pages": 3,
            "chunks": 8,
            "sha256": "a" * 64,
        }
    ]

    document_service._write_manifest(documents)

    assert document_service._read_manifest() == documents


def test_manifest_validation_rejects_non_object_record(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    with pytest.raises(document_service.DocumentManifestError):
        document_service._write_manifest(["not-a-document-object"])


# --------------------------------------------------
# DOCUMENT MANIFEST RELIABILITY TESTS
# --------------------------------------------------

def test_missing_manifest_returns_empty_list(monkeypatch, tmp_path):
    setup_test_storage(monkeypatch, tmp_path)

    assert document_service._read_manifest() == []


def test_unreadable_manifest_raises_document_manifest_error(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    document_service.MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    document_service.MANIFEST_PATH.mkdir()

    with pytest.raises(
        document_service.DocumentManifestError,
        match="Unable to safely read",
    ):
        document_service._read_manifest()


def test_failed_atomic_replace_removes_temporary_file(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    original = [{"id": DOC_ID_1, "filename": "original.txt"}]
    updated = [{"id": DOC_ID_2, "filename": "updated.txt"}]

    document_service._write_manifest(original)

    def fail_rename(source, destination, **kwargs):
        raise OSError("Simulated replacement failure")

    monkeypatch.setattr(document_service.os, "rename", fail_rename)

    with pytest.raises(OSError, match="Simulated replacement failure"):
        document_service._write_manifest(updated)

    temporary_files = list(
        document_service.MANIFEST_PATH.parent.glob(".documents-*.tmp")
    )

    assert temporary_files == []
    assert document_service._read_manifest() == original


def test_failed_manifest_fsync_preserves_original_and_cleans_temp(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    original = [{"id": DOC_ID_1, "filename": "original.txt"}]
    updated = [{"id": DOC_ID_2, "filename": "updated.txt"}]

    document_service._write_manifest(original)

    def fail_fsync(file_descriptor):
        raise OSError("Simulated fsync failure")

    monkeypatch.setattr(document_service.os, "fsync", fail_fsync)

    with pytest.raises(OSError, match="Simulated fsync failure"):
        document_service._write_manifest(updated)

    temporary_files = list(
        document_service.MANIFEST_PATH.parent.glob(".documents-*.tmp")
    )

    assert temporary_files == []
    assert document_service._read_manifest() == original


def test_successful_manifest_write_leaves_no_temporary_files(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    documents = [
        {"id": DOC_ID_1, "filename": "report.txt"},
        {"id": DOC_ID_2, "filename": "notes.txt"},
    ]

    document_service._write_manifest(documents)

    temporary_files = list(
        document_service.MANIFEST_PATH.parent.glob(".documents-*.tmp")
    )

    assert temporary_files == []
    assert document_service._read_manifest() == documents


# --------------------------------------------------
# UPLOAD FILENAME VALIDATION TESTS
# --------------------------------------------------

@pytest.mark.parametrize(
    "filename",
    [
        "../report.txt",
        "..\\report.txt",
        "folder/report.txt",
        "folder\\report.txt",
        "/etc/passwd.txt",
        "C:\\Users\\report.txt",
        "CON.txt",
        "PRN.txt",
        "AUX.txt",
        "NUL.pdf",
        "COM1.txt",
        "LPT1.pdf",
        "report?.txt",
        "report*.txt",
        "report|name.txt",
        "report:name.txt",
        "report<name>.txt",
        "report.txt.",
        "report\x00.txt",
        "report\n.txt",
    ],
)
def test_unsafe_upload_filenames_are_rejected(
    filename,
    tmp_path,
    monkeypatch,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="Invalid filename|invalid characters|Reserved"):
        document_service.ingest_file(
            filename,
            b"Sample document content.",
            user_id=TEST_USER_ID,
        )

    assert not upload_dir.exists()


@pytest.mark.parametrize(
    "filename",
    [
        "report.txt",
        "research-paper.pdf",
        "my_document.txt",
        "Project Notes.txt",
        "Résumé.pdf",
    ],
)
def test_valid_upload_filenames_are_accepted(
    filename,
    tmp_path,
    monkeypatch,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)

    monkeypatch.setattr(document_service, "split_text", fake_split_text)
    monkeypatch.setattr(
        document_service,
        "add_chunks",
        lambda texts, metadatas, ids, *, user_id: None,
    )

    if filename.lower().endswith(".pdf"):
        monkeypatch.setattr(
            document_service,
            "_extract_text",
            lambda path, file_type: ("Sample document content.", 1),
        )

    result = document_service.ingest_file(
        filename,
        b"Sample document content.",
        user_id=TEST_USER_ID,
    )

    assert result["filename"] == filename
    assert result["chunks"] == 1
    assert len(list(upload_dir.iterdir())) == 1


# --------------------------------------------------
# PRODUCTION FILESYSTEM SECURITY TESTS
# --------------------------------------------------

def test_read_regular_file_reads_normal_file(tmp_path):
    file_path = tmp_path / "safe.txt"
    file_path.write_bytes(b"Safe document content.")

    result = document_service._read_regular_file(file_path)

    assert result == b"Safe document content."


def test_read_regular_file_rejects_symlink(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"Private target content.")

    symlink = tmp_path / "linked.txt"

    try:
        symlink.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable.")

    with pytest.raises(OSError):
        document_service._read_regular_file(symlink)

    assert target.read_bytes() == b"Private target content."


def test_read_regular_file_rejects_directory(tmp_path):
    directory = tmp_path / "directory"
    directory.mkdir()

    with pytest.raises(OSError):
        document_service._read_regular_file(directory)


def test_create_regular_file_creates_file(tmp_path):
    file_path = tmp_path / "created.txt"

    document_service._create_regular_file(
        file_path,
        b"Created securely.",
    )

    assert file_path.exists()
    assert file_path.is_file()
    assert file_path.read_bytes() == b"Created securely."


def test_create_regular_file_does_not_overwrite_existing_file(tmp_path):
    file_path = tmp_path / "existing.txt"
    file_path.write_bytes(b"Original content.")

    with pytest.raises(FileExistsError):
        document_service._create_regular_file(
            file_path,
            b"Replacement content.",
        )

    assert file_path.read_bytes() == b"Original content."


def test_create_regular_file_rejects_existing_symlink(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"Original target.")

    symlink = tmp_path / "linked.txt"

    try:
        symlink.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable.")

    with pytest.raises(OSError):
        document_service._create_regular_file(
            symlink,
            b"Malicious replacement.",
        )

    assert target.read_bytes() == b"Original target."


def test_create_regular_file_rejects_directory(tmp_path):
    directory = tmp_path / "directory"
    directory.mkdir()

    with pytest.raises(OSError):
        document_service._create_regular_file(
            directory,
            b"Invalid content.",
        )


def test_created_file_has_restrictive_permissions(tmp_path):
    import os
    import stat

    if os.name != "posix":
        pytest.skip("POSIX permission test.")

    file_path = tmp_path / "private.txt"

    document_service._create_regular_file(
        file_path,
        b"Private content.",
    )

    permissions = stat.S_IMODE(file_path.stat().st_mode)

    assert permissions & 0o077 == 0


def test_unlink_regular_file_removes_normal_file(tmp_path):
    file_path = tmp_path / "delete.txt"
    file_path.write_bytes(b"Delete me.")

    document_service._unlink_regular_file(file_path)

    assert not file_path.exists()


def test_unlink_regular_file_raises_for_missing_file(tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        document_service._unlink_regular_file(file_path)


def test_unlink_regular_file_rejects_symlink(tmp_path):
    target = tmp_path / "target.txt"
    target.write_bytes(b"Protected content.")

    symlink = tmp_path / "linked.txt"

    try:
        symlink.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable.")

    with pytest.raises(OSError):
        document_service._unlink_regular_file(symlink)

    assert target.read_bytes() == b"Protected content."
    assert symlink.is_symlink()


def test_unlink_regular_file_rejects_directory(tmp_path):
    directory = tmp_path / "directory"
    directory.mkdir()

    with pytest.raises(OSError):
        document_service._unlink_regular_file(directory)

    assert directory.is_dir()


# --------------------------------------------------
# MANIFEST SYMLINK SECURITY TESTS
# --------------------------------------------------

def test_read_manifest_rejects_symlink(monkeypatch, tmp_path):
    setup_test_storage(monkeypatch, tmp_path)

    target = tmp_path / "external.json"
    target.write_text(
        '[{"id": "11111111111141118111111111111111", "filename": "report.txt"}]',
        encoding="utf-8",
    )

    document_service.MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        document_service.MANIFEST_PATH.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable.")

    with pytest.raises(
        document_service.DocumentManifestError,
        match="Unable to safely read",
    ):
        document_service._read_manifest()

    assert target.exists()


def test_write_manifest_rejects_symlink(monkeypatch, tmp_path):
    setup_test_storage(monkeypatch, tmp_path)

    target = tmp_path / "external.json"
    original_content = b'{"protected": true}'
    target.write_bytes(original_content)

    document_service.MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        document_service.MANIFEST_PATH.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable.")

    documents = [
        {"id": DOC_ID_1, "filename": "report.txt"}
    ]

    with pytest.raises(document_service.DocumentManifestError):
        document_service._write_manifest(documents)

    assert target.read_bytes() == original_content
    assert document_service.MANIFEST_PATH.is_symlink()


def test_write_manifest_creates_parent_directory(monkeypatch, tmp_path):
    setup_test_storage(monkeypatch, tmp_path)

    assert not document_service.MANIFEST_PATH.parent.exists()

    documents = [
        {"id": DOC_ID_1, "filename": "report.txt"}
    ]

    document_service._write_manifest(documents)

    assert document_service.MANIFEST_PATH.exists()
    assert document_service._read_manifest() == documents


# --------------------------------------------------
# STORED DOCUMENT SYMLINK SECURITY TESTS
# --------------------------------------------------

def test_remove_document_rejects_symlinked_stored_file(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    document = {
        "id": DOC_ID_1,
        "user_id": TEST_USER_ID,
        "filename": "sample.txt",
        "file_type": "txt",
        "pages": 1,
        "chunks": 1,
    }

    target = tmp_path / "external.txt"
    target.write_bytes(b"Protected external content.")

    stored_file = upload_dir / f"{DOC_ID_1}.txt"

    try:
        stored_file.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links are unavailable.")

    document_service._write_manifest([document])

    with pytest.raises(OSError):
        document_service.remove_document(
            DOC_ID_1,
            user_id=TEST_USER_ID,
        )

    assert target.read_bytes() == b"Protected external content."
    assert stored_file.is_symlink()
    assert document_service.list_documents(user_id=TEST_USER_ID) == [document]


def test_ingestion_does_not_overwrite_preexisting_document_path(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_test_storage(monkeypatch, tmp_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    fixed_id = DOC_ID_4

    monkeypatch.setattr(
        document_service.uuid,
        "uuid4",
        lambda: SimpleNamespace(hex=fixed_id),
    )

    stored_file = upload_dir / f"{fixed_id}.txt"
    stored_file.write_bytes(b"Protected existing content.")

    with pytest.raises(FileExistsError):
        document_service.ingest_file(
            "sample.txt",
            b"New document content.",
            user_id=TEST_USER_ID,
        )

    assert stored_file.read_bytes() == b"Protected existing content."
    assert document_service.list_documents(user_id=TEST_USER_ID) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows-specific security test.")
def test_windows_validate_path_rejects_reparse_directory(
    monkeypatch,
    tmp_path,
):
    reparse_directory = tmp_path / "junction"
    reparse_directory.mkdir()

    original_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        if Path(path) == reparse_directory:
            return SimpleNamespace(
                st_mode=document_service.stat.S_IFDIR | 0o755,
                st_file_attributes=document_service._WINDOWS_REPARSE_POINT,
            )
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(document_service.os, "lstat", fake_lstat)

    with pytest.raises(OSError, match="reparse point"):
        document_service._windows_validate_path(reparse_directory)


@pytest.mark.skipif(os.name != "nt", reason="Windows-specific security test.")
def test_windows_open_regular_file_rejects_reparse_file(
    monkeypatch,
    tmp_path,
):
    file_path = tmp_path / "linked.txt"
    file_path.write_text("Protected content.")

    original_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        if Path(path) == file_path:
            return SimpleNamespace(
                st_mode=document_service.stat.S_IFREG | 0o600,
                st_file_attributes=document_service._WINDOWS_REPARSE_POINT,
            )
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(document_service.os, "lstat", fake_lstat)

    with pytest.raises(OSError, match="regular"):
        document_service._windows_open_regular_file(file_path)


@pytest.mark.skipif(os.name != "nt", reason="Windows-specific security test.")
def test_windows_unlink_rejects_reparse_file(
    monkeypatch,
    tmp_path,
):
    file_path = tmp_path / "linked.txt"
    file_path.write_text("Protected content.")

    original_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        if Path(path) == file_path:
            return SimpleNamespace(
                st_mode=document_service.stat.S_IFREG | 0o600,
                st_file_attributes=document_service._WINDOWS_REPARSE_POINT,
            )
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(document_service.os, "lstat", fake_lstat)

    with pytest.raises(OSError, match="non-regular"):
        document_service._unlink_regular_file(file_path)

    assert file_path.read_text() == "Protected content."


@pytest.mark.skipif(os.name != "nt", reason="Windows-specific security test.")
def test_windows_write_manifest_rejects_reparse_file(
    monkeypatch,
    tmp_path,
):
    setup_test_storage(monkeypatch, tmp_path)

    manifest_path = document_service.MANIFEST_PATH
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    original_content = b'{"protected": true}'
    manifest_path.write_bytes(original_content)

    original_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        if Path(path) == manifest_path:
            return SimpleNamespace(
                st_mode=document_service.stat.S_IFREG | 0o600,
                st_file_attributes=document_service._WINDOWS_REPARSE_POINT,
            )
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(document_service.os, "lstat", fake_lstat)

    documents = [
        {"id": DOC_ID_1, "filename": "report.txt"}
    ]

    with pytest.raises(document_service.DocumentManifestError):
        document_service._write_manifest(documents)

    assert manifest_path.read_bytes() == original_content
    assert list(manifest_path.parent.glob(".documents-*.tmp")) == []
