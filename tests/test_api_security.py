from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import documents, chat


def test_unexpected_upload_error_does_not_leak_internal_details(
    monkeypatch,
    caplog,
    authenticated_client,
):
    secret_error = "DATABASE_PASSWORD=super-secret-value"

    def fail_upload(filename, content, *, user_id):
        raise RuntimeError(secret_error)

    monkeypatch.setattr(
        documents,
        "ingest_file",
        fail_upload,
    )

    response = authenticated_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "test.txt",
                b"Sample document",
                "text/plain",
            )
        },
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Document processing failed. Please try again."
    }
    assert secret_error not in response.text
    assert secret_error in caplog.text


def test_chat_value_error_does_not_leak_internal_details(
    monkeypatch,
    caplog,
    authenticated_client,
):
    secret_error = "INTERNAL_DATABASE_PASSWORD=secret-value"

    def fail_question(question, top_k, *, user_id):
        raise ValueError(secret_error)

    monkeypatch.setattr(
        chat,
        "answer_question",
        fail_question,
    )

    response = authenticated_client.post(
        "/api/v1/chat/ask",
        json={
            "question": "What is this document about?",
            "top_k": 4,
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Invalid question or request parameters."
    }
    assert secret_error not in response.text
    assert secret_error in caplog.text


def test_unexpected_chat_runtime_error_returns_generic_503(
    monkeypatch,
    caplog,
    authenticated_client,
):
    secret_error = "INTERNAL_GEMINI_CONFIGURATION_SECRET"

    def fail_question(question, top_k, *, user_id):
        raise RuntimeError(secret_error)

    monkeypatch.setattr(
        chat,
        "answer_question",
        fail_question,
    )

    response = authenticated_client.post(
        "/api/v1/chat/ask",
        json={
            "question": "What is this document about?",
            "top_k": 4,
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": (
            "The AI service is temporarily unavailable. "
            "Please try again."
        )
    }
    assert secret_error not in response.text
    assert secret_error in caplog.text


def test_unexpected_chat_exception_returns_generic_500(
    monkeypatch,
    caplog,
    authenticated_client,
):
    secret_error = "INTERNAL_SERVICE_SECRET"

    def fail_question(question, top_k, *, user_id):
        raise Exception(secret_error)

    monkeypatch.setattr(
        chat,
        "answer_question",
        fail_question,
    )

    response = authenticated_client.post(
        "/api/v1/chat/ask",
        json={
            "question": "What is this document about?",
            "top_k": 4,
        },
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Question processing failed. Please try again."
    }
    assert secret_error not in response.text
    assert secret_error in caplog.text


def test_chat_rejects_invalid_request_with_http_422(
    authenticated_client,
):
    response = authenticated_client.post(
        "/api/v1/chat/ask",
        json={
            "question": "Hi",
            "top_k": 4,
        },
    )

    assert response.status_code == 422

# --------------------------------------------------
# AUTHENTICATION AND USER ISOLATION API TESTS
# --------------------------------------------------

def test_document_upload_passes_authenticated_user_id(
    monkeypatch,
    authenticated_client,
):
    captured = {}

    def fake_ingest_file(filename, content, *, user_id):
        captured["filename"] = filename
        captured["content"] = content
        captured["user_id"] = user_id

        return {
            "id": "document-123",
            "filename": filename,
        }

    monkeypatch.setattr(
        documents,
        "ingest_file",
        fake_ingest_file,
    )

    response = authenticated_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "test.txt",
                b"Private document content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 201
    assert captured["filename"] == "test.txt"
    assert captured["content"] == b"Private document content"
    assert captured["user_id"] == (
        "00000000-0000-4000-8000-000000000001"
    )


def test_document_list_passes_authenticated_user_id(
    monkeypatch,
    authenticated_client,
):
    captured = {}

    def fake_list_documents(*, user_id):
        captured["user_id"] = user_id

        return [
            {
                "id": "document-123",
                "filename": "private.txt",
            }
        ]

    monkeypatch.setattr(
        documents,
        "list_documents",
        fake_list_documents,
    )

    response = authenticated_client.get(
        "/api/v1/documents"
    )

    assert response.status_code == 200
    assert captured["user_id"] == (
        "00000000-0000-4000-8000-000000000001"
    )
    assert len(response.json()["documents"]) == 1


def test_user_cannot_delete_another_users_document(
    monkeypatch,
    authenticated_client,
):
    captured = {}

    def fake_remove_document(document_id, *, user_id):
        captured["document_id"] = document_id
        captured["user_id"] = user_id

        # Simulate that this document belongs to another user.
        return False

    monkeypatch.setattr(
        documents,
        "remove_document",
        fake_remove_document,
    )

    response = authenticated_client.delete(
        "/api/v1/documents/another-users-document"
    )

    assert response.status_code == 404
    assert response.json() == {
        "detail": "Document not found."
    }

    assert captured["document_id"] == (
        "another-users-document"
    )
    assert captured["user_id"] == (
        "00000000-0000-4000-8000-000000000001"
    )


def test_chat_passes_authenticated_user_id(
    monkeypatch,
    authenticated_client,
):
    captured = {}

    def fake_answer_question(
        question,
        top_k,
        *,
        user_id,
    ):
        captured["question"] = question
        captured["top_k"] = top_k
        captured["user_id"] = user_id

        return (
            "This is a test answer.",
            [],
        )

    monkeypatch.setattr(
        chat,
        "answer_question",
        fake_answer_question,
    )

    response = authenticated_client.post(
        "/api/v1/chat/ask",
        json={
            "question": "What is this document about?",
            "top_k": 4,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "This is a test answer."
    )

    assert captured["question"] == (
        "What is this document about?"
    )
    assert captured["top_k"] == 4
    assert captured["user_id"] == (
        "00000000-0000-4000-8000-000000000001"
    )


def test_document_upload_requires_authentication(client):
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "test.txt",
                b"Private document content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 401


def test_document_delete_requires_authentication(client):
    response = client.delete(
        "/api/v1/documents/document-123"
    )

    assert response.status_code == 401

def test_chat_requires_authentication(client):
    response = client.post(
        "/api/v1/chat/ask",
        json={
            "question": "What is this document about?",
            "top_k": 4,
        },
    )

    assert response.status_code == 401
