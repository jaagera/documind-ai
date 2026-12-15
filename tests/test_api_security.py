from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import documents, chat


client = TestClient(app)


def test_unexpected_upload_error_does_not_leak_internal_details(
    monkeypatch,
    caplog,
):
    secret_error = "DATABASE_PASSWORD=super-secret-value"

    def fail_upload(filename, content):
        raise RuntimeError(secret_error)

    monkeypatch.setattr(documents, "ingest_file", fail_upload)

    response = client.post(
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
):
    secret_error = "INTERNAL_DATABASE_PASSWORD=secret-value"

    def fail_question(question, top_k):
        raise ValueError(secret_error)

    monkeypatch.setattr(chat, "answer_question", fail_question)

    response = client.post(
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

    def fail_question(question, top_k):
        raise ValueError(secret_error)

    monkeypatch.setattr(chat, "answer_question", fail_question)

    response = client.post(
        "/api/v1/chat/ask",
        json={
            "question": "What is this document about?",
            "top_k": 4,
        },
    )

    assert response.status_code == 400
    assert secret_error not in response.text


def test_unexpected_chat_runtime_error_returns_generic_503(
    monkeypatch,
    caplog,
):
    secret_error = "INTERNAL_GEMINI_CONFIGURATION_SECRET"

    def fail_question(question, top_k):
        raise RuntimeError(secret_error)

    monkeypatch.setattr(chat, "answer_question", fail_question)

    response = client.post(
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
):
    secret_error = "INTERNAL_SERVICE_SECRET"

    def fail_question(question, top_k):
        raise Exception(secret_error)

    monkeypatch.setattr(chat, "answer_question", fail_question)

    response = client.post(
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


def test_chat_rejects_invalid_request_with_http_422():
    response = client.post(
        "/api/v1/chat/ask",
        json={
            "question": "Hi",
            "top_k": 4,
        },
    )

    assert response.status_code == 422
