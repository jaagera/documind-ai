
from fastapi.testclient import TestClient

from app.api.routes import health
from app.main import app


client = TestClient(app)


def test_liveness_returns_alive():
    response = client.get("/api/v1/health/live")

    assert response.status_code == 200
    assert response.json() == {
        "status": "alive",
        "service": "DocuMind AI",
    }


def test_liveness_does_not_depend_on_vector_database(monkeypatch):
    def fail_database_check():
        raise RuntimeError("Database unavailable")

    monkeypatch.setattr(health, "count_chunks", fail_database_check)

    response = client.get("/api/v1/health/live")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_readiness_returns_stored_chunk_count(monkeypatch):
    monkeypatch.setattr(health, "count_chunks", lambda: 12)

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "service": "DocuMind AI",
        "stored_chunks": 12,
    }


def test_readiness_returns_503_when_database_is_unavailable(
    monkeypatch,
):
    def fail_database_check():
        raise RuntimeError("Internal database error")

    monkeypatch.setattr(health, "count_chunks", fail_database_check)

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "service": "DocuMind AI",
        "detail": "Vector database is unavailable.",
    }

    assert "Internal database error" not in response.text


def test_legacy_health_endpoint_remains_compatible(monkeypatch):
    monkeypatch.setattr(health, "count_chunks", lambda: 5)

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "DocuMind AI",
        "stored_chunks": 5,
    }


def test_legacy_health_endpoint_returns_503_on_database_failure(
    monkeypatch,
):
    def fail_database_check():
        raise RuntimeError("Database unavailable")

    monkeypatch.setattr(health, "count_chunks", fail_database_check)

    response = client.get("/api/v1/health")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
