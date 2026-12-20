
"""
Read-only reconciliation of DocuMind document storage.

Compares:
- Document manifest records.
- Physical uploaded PDF/TXT files.
- Chroma vector records.

This service never modifies, deletes, restores, or repairs stored data.
"""

from collections import defaultdict
from pathlib import Path

from app.rag.vector_store import get_collection_page
from app.services import document_service


RECONCILIATION_PAGE_SIZE = 500


def _add_issue(
    issues: list[dict],
    issue_type: str,
    detail: str,
    document_id: str | None = None,
) -> None:
    issue = {
        "type": issue_type,
        "detail": detail,
    }

    if document_id is not None:
        issue["document_id"] = document_id

    issues.append(issue)


def _document_file_type(document: dict) -> str:
    """Support current and legacy manifest records."""

    file_type = document.get("file_type")

    if file_type is None:
        file_type = (
            Path(document["filename"])
            .suffix
            .lower()
            .lstrip(".")
        )

    return file_type


def _inspect_uploaded_files(
    manifest_by_id: dict[str, dict],
    issues: list[dict],
) -> None:
    """Compare manifest documents with physical uploaded files."""

    upload_dir = document_service.UPLOAD_DIR
    actual_files = {}

    if upload_dir.exists():
        for path in upload_dir.iterdir():
            if not path.is_file():
                continue

            if path.suffix.lower() not in {".pdf", ".txt"}:
                continue

            actual_files.setdefault(path.stem, []).append(path)

    for document_id, document in manifest_by_id.items():
        file_type = _document_file_type(document)

        expected_path = (
            upload_dir / f"{document_id}.{file_type}"
        )

        if not expected_path.is_file():
            _add_issue(
                issues,
                "missing_uploaded_file",
                f"Expected uploaded file is missing: {expected_path.name}",
                document_id,
            )

        matching_files = actual_files.get(document_id, [])

        if len(matching_files) > 1:
            _add_issue(
                issues,
                "duplicate_uploaded_files",
                "Multiple uploaded files exist for this document.",
                document_id,
            )

        for actual_path in matching_files:
            if actual_path != expected_path:
                _add_issue(
                    issues,
                    "unexpected_uploaded_file",
                    (
                        "Unexpected uploaded filename or extension: "
                        f"{actual_path.name}"
                    ),
                    document_id,
                )

    for document_id, paths in actual_files.items():
        if document_id not in manifest_by_id:
            for path in paths:
                _add_issue(
                    issues,
                    "orphaned_uploaded_file",
                    (
                        "File is not registered in the manifest: "
                        f"{path.name}"
                    ),
                    document_id,
                )


def _inspect_vector_records(
    manifest_by_id: dict[str, dict],
    issues: list[dict],
) -> dict:
    """Inspect Chroma records using bounded pagination."""

    vector_counts = defaultdict(int)
    chunk_indexes = defaultdict(set)

    total_records = 0
    offset = 0

    while True:
        page = get_collection_page(
            limit=RECONCILIATION_PAGE_SIZE,
            offset=offset,
        )

        ids = page.get("ids") or []
        metadatas = page.get("metadatas") or []

        if not ids:
            break

        if len(ids) != len(metadatas):
            raise ValueError(
                "Chroma returned incomplete reconciliation metadata."
            )

        for index, chunk_id in enumerate(ids):
            metadata = metadatas[index]
            total_records += 1

            if not isinstance(metadata, dict):
                _add_issue(
                    issues,
                    "invalid_chunk_metadata",
                    f"Chunk {chunk_id} has missing or invalid metadata.",
                )
                continue

            document_id = metadata.get("document_id")

            if (
                not isinstance(document_id, str)
                or not document_id.strip()
            ):
                _add_issue(
                    issues,
                    "invalid_chunk_metadata",
                    f"Chunk {chunk_id} has an invalid document_id.",
                )
                continue

            if document_id not in manifest_by_id:
                _add_issue(
                    issues,
                    "orphaned_vector_chunk",
                    (
                        f"Chunk {chunk_id} references an "
                        "unregistered document."
                    ),
                    document_id,
                )
                continue

            # Validate the chunk index before counting this chunk.
            chunk_index = metadata.get("chunk_index")

            if (
                isinstance(chunk_index, bool)
                or not isinstance(chunk_index, int)
                or chunk_index < 0
            ):
                _add_issue(
                    issues,
                    "invalid_chunk_metadata",
                    f"Chunk {chunk_id} has an invalid chunk_index.",
                    document_id,
                )
                continue

            # Verify vector ownership against manifest ownership.
            expected_owner = manifest_by_id[document_id].get("user_id")
            actual_owner = metadata.get("user_id")

            if expected_owner is None:
                if actual_owner is not None:
                    _add_issue(
                        issues,
                        "ownership_mismatch",
                        (
                            f"Legacy document chunk {chunk_id} "
                            "unexpectedly contains an owner."
                        ),
                        document_id,
                    )

            elif actual_owner is None:
                _add_issue(
                    issues,
                    "missing_chunk_owner",
                    (
                        f"Chunk {chunk_id} is missing its "
                        "document owner."
                    ),
                    document_id,
                )

            elif actual_owner != expected_owner:
                _add_issue(
                    issues,
                    "ownership_mismatch",
                    (
                        f"Chunk {chunk_id} does not belong to "
                        "the owner recorded in the manifest."
                    ),
                    document_id,
                )

            # Count each validly identified chunk exactly once.
            vector_counts[document_id] += 1

            if chunk_index in chunk_indexes[document_id]:
                _add_issue(
                    issues,
                    "duplicate_chunk_index",
                    f"Duplicate chunk index: {chunk_index}.",
                    document_id,
                )

            chunk_indexes[document_id].add(chunk_index)

            expected_id = f"{document_id}_{chunk_index}"

            if chunk_id != expected_id:
                _add_issue(
                    issues,
                    "invalid_chunk_id",
                    (
                        f"Expected chunk ID {expected_id}; "
                        f"received {chunk_id}."
                    ),
                    document_id,
                )

            expected_filename = manifest_by_id[
                document_id
            ]["filename"]

            if metadata.get("filename") != expected_filename:
                _add_issue(
                    issues,
                    "invalid_chunk_metadata",
                    f"Chunk {chunk_id} has an inconsistent filename.",
                    document_id,
                )

            page_number = metadata.get("page")

            if page_number is not None and (
                isinstance(page_number, bool)
                or not isinstance(page_number, int)
                or page_number < 1
            ):
                _add_issue(
                    issues,
                    "invalid_chunk_metadata",
                    f"Chunk {chunk_id} has an invalid page number.",
                    document_id,
                )

        offset += len(ids)

        if len(ids) < RECONCILIATION_PAGE_SIZE:
            break

    return {
        "total_records": total_records,
        "document_counts": dict(vector_counts),
        "chunk_indexes": {
            document_id: sorted(indexes)
            for document_id, indexes in chunk_indexes.items()
        },
    }


def reconcile_storage() -> dict:
    """
    Compare the manifest, uploaded files and vector records.

    This function is read-only.

    Raises an exception if a storage source cannot be inspected.
    """

    issues = []

    # 1. Read the manifest.
    documents = document_service._read_manifest()

    manifest_by_id = {
        document["id"]: document
        for document in documents
    }

    # 2. Inspect uploaded files.
    _inspect_uploaded_files(
        manifest_by_id,
        issues,
    )

    # 3. Inspect Chroma vector records.
    vector_result = _inspect_vector_records(
        manifest_by_id,
        issues,
    )

    vector_counts = vector_result["document_counts"]
    chunk_indexes = vector_result["chunk_indexes"]

    # 4. Compare expected and actual chunk counts and indexes.
    for document_id, document in manifest_by_id.items():
        expected_chunks = document.get("chunks")

        if expected_chunks is None:
            continue

        actual_chunks = vector_counts.get(document_id, 0)

        if actual_chunks < expected_chunks:
            _add_issue(
                issues,
                "missing_vector_chunks",
                (
                    f"Expected {expected_chunks} chunks; "
                    f"found {actual_chunks}."
                ),
                document_id,
            )

        elif actual_chunks > expected_chunks:
            _add_issue(
                issues,
                "unexpected_vector_chunks",
                (
                    f"Expected {expected_chunks} chunks; "
                    f"found {actual_chunks}."
                ),
                document_id,
            )

        actual_indexes = chunk_indexes.get(document_id, [])
        expected_indexes = list(range(expected_chunks))

        if actual_indexes != expected_indexes:
            _add_issue(
                issues,
                "inconsistent_chunk_indexes",
                (
                    f"Expected indexes {expected_indexes}; "
                    f"found {actual_indexes}."
                ),
                document_id,
            )

    # 5. Produce a deterministic report.
    issues.sort(
        key=lambda item: (
            item.get("document_id", ""),
            item["type"],
            item["detail"],
        )
    )

    return {
        "status": "healthy" if not issues else "degraded",
        "documents_checked": len(documents),
        "uploaded_directory_exists": (
            document_service.UPLOAD_DIR.exists()
        ),
        "vector_chunks_checked": vector_result["total_records"],
        "issues_count": len(issues),
        "issues": issues,
    }
