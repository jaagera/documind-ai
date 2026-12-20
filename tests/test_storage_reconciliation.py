
import pytest

from app.services import document_service
from app.services import storage_reconciliation as reconciliation


def setup_storage(monkeypatch, tmp_path, documents, records):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    monkeypatch.setattr(
        document_service,
        "UPLOAD_DIR",
        upload_dir,
    )

    monkeypatch.setattr(
        document_service,
        "_read_manifest",
        lambda: documents,
    )

    monkeypatch.setattr(
        reconciliation,
        "get_collection_page",
        lambda limit, offset: {
            "ids": [
                record["id"]
                for record in records[offset:offset + limit]
            ],
            "metadatas": [
                record["metadata"]
                for record in records[offset:offset + limit]
            ],
        },
    )

    return upload_dir


def make_document(document_id="doc-1", chunks=2):
    return {
        "id": document_id,
        "filename": "sample.txt",
        "file_type": "txt",
        "pages": 1,
        "chunks": chunks,
    }


def make_chunk(document_id="doc-1", index=0):
    return {
        "id": f"{document_id}_{index}",
        "metadata": {
            "document_id": document_id,
            "filename": "sample.txt",
            "chunk_index": index,
        },
    }


def test_empty_storage_is_healthy(monkeypatch, tmp_path):
    setup_storage(
        monkeypatch,
        tmp_path,
        [],
        [],
    )

    result = reconciliation.reconcile_storage()

    assert result["status"] == "healthy"
    assert result["documents_checked"] == 0
    assert result["vector_chunks_checked"] == 0
    assert result["issues_count"] == 0


def test_consistent_document_storage_is_healthy(
    monkeypatch,
    tmp_path,
):
    document = make_document()

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        [
            make_chunk(index=0),
            make_chunk(index=1),
        ],
    )

    (upload_dir / "doc-1.txt").write_text(
        "Sample document",
        encoding="utf-8",
    )

    result = reconciliation.reconcile_storage()

    assert result["status"] == "healthy"
    assert result["documents_checked"] == 1
    assert result["vector_chunks_checked"] == 2
    assert result["issues"] == []


def test_missing_uploaded_file_is_detected(
    monkeypatch,
    tmp_path,
):
    setup_storage(
        monkeypatch,
        tmp_path,
        [make_document()],
        [
            make_chunk(index=0),
            make_chunk(index=1),
        ],
    )

    result = reconciliation.reconcile_storage()

    assert result["status"] == "degraded"

    assert any(
        issue["type"] == "missing_uploaded_file"
        for issue in result["issues"]
    )


def test_missing_vector_chunks_are_detected(
    monkeypatch,
    tmp_path,
):
    document = make_document()

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        [
            make_chunk(index=0),
        ],
    )

    (upload_dir / "doc-1.txt").write_text(
        "Sample document",
        encoding="utf-8",
    )

    result = reconciliation.reconcile_storage()

    issue_types = {
        issue["type"]
        for issue in result["issues"]
    }

    assert "missing_vector_chunks" in issue_types


def test_orphaned_uploaded_file_is_detected(
    monkeypatch,
    tmp_path,
):
    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [],
        [],
    )

    (upload_dir / "orphan.txt").write_text(
        "Orphaned document",
        encoding="utf-8",
    )

    result = reconciliation.reconcile_storage()

    assert any(
        issue["type"] == "orphaned_uploaded_file"
        for issue in result["issues"]
    )


def test_orphaned_vector_chunk_is_detected(
    monkeypatch,
    tmp_path,
):
    setup_storage(
        monkeypatch,
        tmp_path,
        [],
        [
            {
                "id": "orphan-1_0",
                "metadata": {
                    "document_id": "orphan-1",
                    "filename": "orphan.txt",
                    "chunk_index": 0,
                },
            },
        ],
    )

    result = reconciliation.reconcile_storage()

    assert any(
        issue["type"] == "orphaned_vector_chunk"
        for issue in result["issues"]
    )


def test_invalid_chunk_metadata_is_detected(
    monkeypatch,
    tmp_path,
):
    document = make_document(chunks=1)

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        [
            {
                "id": "doc-1_invalid",
                "metadata": {
                    "document_id": "doc-1",
                    "filename": "wrong.txt",
                    "chunk_index": True,
                    "page": 0,
                },
            },
        ],
    )

    (upload_dir / "doc-1.txt").write_text(
        "Sample document",
        encoding="utf-8",
    )

    result = reconciliation.reconcile_storage()

    issue_types = {
        issue["type"]
        for issue in result["issues"]
    }

    assert "invalid_chunk_metadata" in issue_types
    assert "inconsistent_chunk_indexes" in issue_types


def test_duplicate_chunk_indexes_are_detected(
    monkeypatch,
    tmp_path,
):
    document = make_document(chunks=2)

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        [
            make_chunk(index=0),
            make_chunk(index=0),
        ],
    )

    (upload_dir / "doc-1.txt").write_text(
        "Sample document",
        encoding="utf-8",
    )

    result = reconciliation.reconcile_storage()

    assert any(
        issue["type"] == "duplicate_chunk_index"
        for issue in result["issues"]
    )


def test_missing_chunk_index_is_detected(
    monkeypatch,
    tmp_path,
):
    document = make_document(chunks=2)

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        [
            make_chunk(index=0),
            make_chunk(index=2),
        ],
    )

    (upload_dir / "doc-1.txt").write_text(
        "Sample document",
        encoding="utf-8",
    )

    result = reconciliation.reconcile_storage()

    assert any(
        issue["type"] == "inconsistent_chunk_indexes"
        for issue in result["issues"]
    )


def test_unreadable_manifest_failure_propagates(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        document_service,
        "UPLOAD_DIR",
        tmp_path / "uploads",
    )

    def fail_manifest():
        raise RuntimeError("Manifest unavailable")

    monkeypatch.setattr(
        document_service,
        "_read_manifest",
        fail_manifest,
    )

    with pytest.raises(
        RuntimeError,
        match="Manifest unavailable",
    ):
        reconciliation.reconcile_storage()


def test_collection_failure_propagates(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        document_service,
        "_read_manifest",
        lambda: [],
    )

    monkeypatch.setattr(
        document_service,
        "UPLOAD_DIR",
        tmp_path / "uploads",
    )

    def fail_collection(limit, offset):
        raise RuntimeError("Chroma unavailable")

    monkeypatch.setattr(
        reconciliation,
        "get_collection_page",
        fail_collection,
    )

    with pytest.raises(
        RuntimeError,
        match="Chroma unavailable",
    ):
        reconciliation.reconcile_storage()


def test_reconciliation_does_not_modify_uploaded_files(
    monkeypatch,
    tmp_path,
):
    document = make_document()

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        [
            make_chunk(index=0),
            make_chunk(index=1),
        ],
    )

    original_file = upload_dir / "doc-1.txt"

    original_file.write_text(
        "Original content",
        encoding="utf-8",
    )

    original_content = original_file.read_bytes()

    reconciliation.reconcile_storage()

    assert original_file.read_bytes() == original_content


def test_reconciliation_inspects_all_records_across_pages(
    monkeypatch,
    tmp_path,
):
    total_chunks = 501

    document = make_document(chunks=total_chunks)

    records = [
        make_chunk(index=index)
        for index in range(total_chunks)
    ]

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        records,
    )

    (upload_dir / "doc-1.txt").write_text(
        "Sample document",
        encoding="utf-8",
    )

    requested_pages = []

    original_get_page = reconciliation.get_collection_page

    def track_pagination(limit, offset):
        requested_pages.append((limit, offset))
        return original_get_page(limit, offset)

    monkeypatch.setattr(
        reconciliation,
        "get_collection_page",
        track_pagination,
    )

    result = reconciliation.reconcile_storage()

    assert requested_pages == [
        (500, 0),
        (500, 500),
    ]

    assert result["status"] == "healthy"
    assert result["documents_checked"] == 1
    assert result["vector_chunks_checked"] == total_chunks
    assert result["issues_count"] == 0
    assert result["issues"] == []

def test_matching_document_and_chunk_owners_are_healthy(
    monkeypatch,
    tmp_path,
):
    owner_id = "00000000-0000-4000-8000-000000000001"

    document = {
        **make_document(chunks=1),
        "user_id": owner_id,
    }

    chunk = make_chunk(index=0)
    chunk["metadata"]["user_id"] = owner_id

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        [chunk],
    )

    (upload_dir / "doc-1.txt").write_text(
        "Sample document",
        encoding="utf-8",
    )

    result = reconciliation.reconcile_storage()

    assert result["status"] == "healthy"
    assert result["issues"] == []


def test_missing_chunk_owner_is_detected(
    monkeypatch,
    tmp_path,
):
    owner_id = "00000000-0000-4000-8000-000000000001"

    document = {
        **make_document(chunks=1),
        "user_id": owner_id,
    }

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        [make_chunk(index=0)],
    )

    (upload_dir / "doc-1.txt").write_text(
        "Sample document",
        encoding="utf-8",
    )

    result = reconciliation.reconcile_storage()

    assert any(
        issue["type"] == "missing_chunk_owner"
        for issue in result["issues"]
    )


def test_different_chunk_owner_is_detected(
    monkeypatch,
    tmp_path,
):
    owner_a = "00000000-0000-4000-8000-000000000001"
    owner_b = "00000000-0000-4000-8000-000000000002"

    document = {
        **make_document(chunks=1),
        "user_id": owner_a,
    }

    chunk = make_chunk(index=0)
    chunk["metadata"]["user_id"] = owner_b

    upload_dir = setup_storage(
        monkeypatch,
        tmp_path,
        [document],
        [chunk],
    )

    (upload_dir / "doc-1.txt").write_text(
        "Sample document",
        encoding="utf-8",
    )

    result = reconciliation.reconcile_storage()

    assert any(
        issue["type"] == "ownership_mismatch"
        for issue in result["issues"]
    )
