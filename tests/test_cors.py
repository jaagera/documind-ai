
from fastapi.testclient import TestClient

from app.core.config import CORS_ORIGINS
from app.main import app


client = TestClient(app)


def test_allowed_origin_receives_cors_headers():
    origin = CORS_ORIGINS[0]

    response = client.options(
        "/api/v1/health/live",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_unapproved_origin_is_rejected():
    response = client.options(
        "/api/v1/health/live",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_cors_allows_credentials_for_approved_origin():
    origin = CORS_ORIGINS[0]

    response = client.options(
        "/api/v1/health/live",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert (
        response.headers["access-control-allow-credentials"]
        == "true"
    )
