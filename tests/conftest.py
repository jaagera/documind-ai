
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.security import get_current_active_user


TEST_USER_ID = UUID(
    "00000000-0000-4000-8000-000000000001"
)


@pytest.fixture
def test_user():
    """Provide a predictable authenticated test user."""
    return SimpleNamespace(
        id=TEST_USER_ID,
        is_active=True,
    )


@pytest.fixture
def authenticated_client(test_user):
    """
    Provide an API client authenticated as the test user.
    """
    app.dependency_overrides[
        get_current_active_user
    ] = lambda: test_user

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(
            get_current_active_user,
            None,
        )


@pytest.fixture
def client():
    """
    Provide an API client without authentication overrides.
    """
    app.dependency_overrides.pop(
        get_current_active_user,
        None,
    )

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(
            get_current_active_user,
            None,
        )
