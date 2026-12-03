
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
