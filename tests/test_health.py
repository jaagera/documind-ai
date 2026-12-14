
import importlib

import pytest
from fastapi.testclient import TestClient

from app.api.routes import health
from app.main import app


main_module = importlib.import_module("app.main")
client = TestClient(app)


@pytest.fixture(autouse=True)
def healthy_reconciliation():
    """Give ordinary health tests a healthy startup report."""

    app.state.storage_reconciliation = {
        "status": "healthy",
        "documents_checked": 2,
        "vector_chunks_checked": 12,
        "issues_count": 0,
        "issues": [],
    }


def test_liveness_endpoint_returns_alive():
    response = client.get("/api/v1/health/live")

    assert response.status_code == 200
    assert response.json() == {
        "status": "alive",
        "service": health.APP_NAME,
    }


def test_liveness_endpoint_does_not_depend_on_database(monkeypatch):
    def fail_database_check():
        raise RuntimeError("Database unavailable")

    monkeypatch.setattr(health, "count_chunks", fail_database_check)

    response = client.get("/api/v1/health/live")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_liveness_endpoint_does_not_depend_on_reconciliation(monkeypatch):
    monkeypatch.delattr(
        app.state,
        "storage_reconciliation",
        raising=False,
    )

    response = client.get("/api/v1/health/live")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_readiness_endpoint_returns_ready_when_storage_is_healthy(
    monkeypatch,
):
    monkeypatch.setattr(health, "count_chunks", lambda: 12)

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "service": health.APP_NAME,
        "stored_chunks": 12,
    }


def test_readiness_endpoint_returns_503_when_database_unavailable(
    monkeypatch,
):
    def fail_database_check():
        raise RuntimeError("Database unavailable")

    monkeypatch.setattr(health, "count_chunks", fail_database_check)

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["detail"] == "Vector database is unavailable."


def test_readiness_endpoint_returns_503_when_reconciliation_detects_issues(
    monkeypatch,
):
    monkeypatch.setattr(health, "count_chunks", lambda: 12)

    monkeypatch.setattr(
        app.state,
        "storage_reconciliation",
        {
            "status": "unhealthy",
            "documents_checked": 2,
            "vector_chunks_checked": 12,
            "issues_count": 1,
            "issues": ["A document has missing vector chunks."],
        },
    )

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert "reconciliation" in response.json()["detail"].lower()


def test_readiness_endpoint_returns_503_before_reconciliation(
    monkeypatch,
):
    monkeypatch.setattr(health, "count_chunks", lambda: 12)

    monkeypatch.setattr(
        app.state,
        "storage_reconciliation",
        {
            "status": "not_run",
            "issues_count": 0,
            "issues": [],
        },
    )

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_legacy_health_endpoint_preserves_original_response(
    monkeypatch,
):
    monkeypatch.setattr(health, "count_chunks", lambda: 12)

    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": health.APP_NAME,
        "stored_chunks": 12,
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


def test_startup_runs_storage_reconciliation(monkeypatch):
    expected_report = {
        "status": "healthy",
        "documents_checked": 3,
        "vector_chunks_checked": 15,
        "issues_count": 0,
        "issues": [],
    }

    reconciliation_calls = []

    def fake_reconcile_storage():
        reconciliation_calls.append(True)
        return expected_report

    monkeypatch.setattr(
        main_module,
        "reconcile_storage",
        fake_reconcile_storage,
    )

    with TestClient(app):
        assert app.state.storage_reconciliation == expected_report

    assert len(reconciliation_calls) == 1


def test_startup_continues_when_storage_reconciliation_fails(
    monkeypatch,
):
    def fail_reconciliation():
        raise RuntimeError("Storage reconciliation failed")

    monkeypatch.setattr(
        main_module,
        "reconcile_storage",
        fail_reconciliation,
    )

    with TestClient(app) as startup_client:
        assert app.state.storage_reconciliation == {
            "status": "error",
            "issues_count": 0,
            "issues": [],
        }

        response = startup_client.get("/api/v1/health/live")

        assert response.status_code == 200
        assert response.json()["status"] == "alive"
