
from datetime import timedelta
from types import SimpleNamespace
from uuid import UUID

import jwt
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.routes import auth as auth_routes
from app.core import security
from app.core.rate_limiter import auth_rate_limiter
from app.db.models import User
from app.db.session import get_db
from app.main import app


TEST_SECRET = "test-only-jwt-secret-key-at-least-32-characters-long"
TEST_USER_ID = UUID("00000000-0000-4000-8000-000000000001")
TEST_EMAIL = "jacob@example.com"
TEST_PASSWORD = "StrongTestPassword123!"


class FakeQuery:
    """Minimal SQLAlchemy query substitute for authentication tests."""

    def __init__(self, user):
        self.user = user

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self.user


class FakeDB:
    """Fake database session that never connects to PostgreSQL."""

    def __init__(self, user=None):
        self.user = user
        self.added = []
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def query(self, model):
        assert model is User
        return FakeQuery(self.user)

    def add(self, instance):
        self.added.append(instance)

    def commit(self):
        self.committed = True

    def refresh(self, instance):
        if getattr(instance, "id", None) is None:
            instance.id = TEST_USER_ID

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


@pytest.fixture
def fake_db():
    return FakeDB()


@pytest.fixture
def test_user():
    return SimpleNamespace(
        id=TEST_USER_ID,
        email=TEST_EMAIL,
        password_hash="test-password-hash",
        is_active=True,
    )


@pytest.fixture
def client(monkeypatch, fake_db):
    """Create an isolated API client with no real database connection."""

    import app.main as main_module

    monkeypatch.setattr(
        main_module,
        "reconcile_storage",
        lambda: {
            "status": "healthy",
            "documents_checked": 0,
            "vector_chunks_checked": 0,
            "issues_count": 0,
            "issues": [],
        },
    )

    app.dependency_overrides[get_db] = lambda: fake_db

    # Prevent rate-limit state leaking between tests.
    auth_rate_limiter.clear()

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        auth_rate_limiter.clear()
        app.dependency_overrides.pop(get_db, None)


# --------------------------------------------------
# REGISTRATION TESTS
# --------------------------------------------------

def test_registration_creates_account_successfully(
    client,
    monkeypatch,
):
    expected_user = SimpleNamespace(
        id=TEST_USER_ID,
        email=TEST_EMAIL,
        is_active=True,
    )

    captured = {}

    def fake_register_user(db, email, password):
        captured["email"] = email
        captured["password"] = password
        return expected_user

    monkeypatch.setattr(
        auth_routes,
        "register_user",
        fake_register_user,
    )

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": TEST_EMAIL,
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 201
    assert response.json()["message"] == "Account created successfully."
    assert response.json()["user"]["email"] == TEST_EMAIL
    assert response.json()["user"]["is_active"] is True
    assert "password" not in response.json()["user"]
    assert "password_hash" not in response.json()["user"]

    assert captured["email"] == TEST_EMAIL
    assert captured["password"] == TEST_PASSWORD


def test_registration_rejects_duplicate_email(
    client,
    monkeypatch,
):
    def reject_duplicate(**kwargs):
        raise ValueError(
            "An account with this email already exists."
        )

    monkeypatch.setattr(
        auth_routes,
        "register_user",
        reject_duplicate,
    )

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": TEST_EMAIL,
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"] == (
        "An account with this email already exists."
    )


def test_registration_rejects_invalid_email(client):
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "not-an-email",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 422


def test_registration_rejects_short_password(client):
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": TEST_EMAIL,
            "password": "short",
        },
    )

    assert response.status_code == 422


def test_registration_rejects_whitespace_password(client):
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": TEST_EMAIL,
            "password": "            ",
        },
    )

    assert response.status_code == 422


# --------------------------------------------------
# LOGIN TESTS
# --------------------------------------------------

def test_login_returns_access_token(
    client,
    fake_db,
    test_user,
    monkeypatch,
):
    fake_db.user = test_user

    monkeypatch.setattr(
        auth_routes,
        "verify_password",
        lambda plain, hashed: (
            plain == TEST_PASSWORD
            and hashed == "test-password-hash"
        ),
    )

    monkeypatch.setattr(
        auth_routes,
        "create_access_token",
        lambda subject: "test-access-token",
    )

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": TEST_EMAIL,
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "access_token": "test-access-token",
        "token_type": "bearer",
    }


def test_login_normalizes_email(
    client,
    fake_db,
    test_user,
    monkeypatch,
):
    fake_db.user = test_user

    monkeypatch.setattr(
        auth_routes,
        "verify_password",
        lambda plain, hashed: True,
    )

    monkeypatch.setattr(
        auth_routes,
        "create_access_token",
        lambda subject: "test-access-token",
    )

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": "  JACOB@EXAMPLE.COM  ",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 200


def test_login_rejects_unknown_email(
    client,
    fake_db,
):
    fake_db.user = None

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": "unknown@example.com",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Incorrect email or password."
    )
    assert response.headers["www-authenticate"] == "Bearer"


def test_login_verifies_dummy_hash_for_unknown_email(
    client,
    fake_db,
    monkeypatch,
):
    fake_db.user = None

    verification_calls = []

    def fake_verify_password(plain, hashed):
        verification_calls.append((plain, hashed))
        return False

    monkeypatch.setattr(
        auth_routes,
        "verify_password",
        fake_verify_password,
    )

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": "unknown@example.com",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 401
    assert len(verification_calls) == 1

    supplied_password, supplied_hash = verification_calls[0]

    assert supplied_password == TEST_PASSWORD
    assert supplied_hash == auth_routes._DUMMY_PASSWORD_HASH
    assert supplied_hash


def test_login_rejects_wrong_password(
    client,
    fake_db,
    test_user,
    monkeypatch,
):
    fake_db.user = test_user

    monkeypatch.setattr(
        auth_routes,
        "verify_password",
        lambda plain, hashed: False,
    )

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": TEST_EMAIL,
            "password": "WrongPassword123!",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Incorrect email or password."
    )


def test_login_rejects_inactive_account(
    client,
    fake_db,
    test_user,
    monkeypatch,
):
    test_user.is_active = False
    fake_db.user = test_user

    monkeypatch.setattr(
        auth_routes,
        "verify_password",
        lambda plain, hashed: True,
    )

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": TEST_EMAIL,
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Incorrect email or password."
    )
    assert response.headers["www-authenticate"] == "Bearer"


# --------------------------------------------------
# PASSWORD SECURITY TESTS
# --------------------------------------------------

def test_password_hash_is_not_plain_text():
    hashed = security.hash_password(TEST_PASSWORD)

    assert hashed != TEST_PASSWORD
    assert security.verify_password(TEST_PASSWORD, hashed)


def test_password_verification_rejects_wrong_password():
    hashed = security.hash_password(TEST_PASSWORD)

    assert not security.verify_password(
        "WrongPassword123!",
        hashed,
    )


def test_password_verification_rejects_empty_values():
    assert not security.verify_password("", "some-hash")
    assert not security.verify_password("some-password", "")


def test_hash_password_rejects_empty_password():
    with pytest.raises(ValueError):
        security.hash_password("")


# --------------------------------------------------
# JWT TOKEN TESTS
# --------------------------------------------------

def test_create_and_decode_access_token(monkeypatch):
    monkeypatch.setattr(
        security,
        "JWT_SECRET_KEY",
        TEST_SECRET,
    )

    monkeypatch.setattr(
        security,
        "JWT_ALGORITHM",
        "HS256",
    )

    token = security.create_access_token(TEST_USER_ID)
    payload = security.decode_access_token(token)

    assert payload["sub"] == str(TEST_USER_ID)
    assert payload["type"] == "access"
    assert "iat" in payload
    assert "exp" in payload


def test_decode_access_token_rejects_invalid_token(monkeypatch):
    monkeypatch.setattr(
        security,
        "JWT_SECRET_KEY",
        TEST_SECRET,
    )

    monkeypatch.setattr(
        security,
        "JWT_ALGORITHM",
        "HS256",
    )

    with pytest.raises(jwt.InvalidTokenError):
        security.decode_access_token("not-a-valid-jwt")


def test_decode_access_token_rejects_expired_token(monkeypatch):
    monkeypatch.setattr(
        security,
        "JWT_SECRET_KEY",
        TEST_SECRET,
    )

    monkeypatch.setattr(
        security,
        "JWT_ALGORITHM",
        "HS256",
    )

    token = security.create_access_token(
        TEST_USER_ID,
        expires_delta=timedelta(seconds=-10),
    )

    with pytest.raises(jwt.ExpiredSignatureError):
        security.decode_access_token(token)


def test_decode_access_token_rejects_wrong_token_type(monkeypatch):
    monkeypatch.setattr(
        security,
        "JWT_SECRET_KEY",
        TEST_SECRET,
    )

    monkeypatch.setattr(
        security,
        "JWT_ALGORITHM",
        "HS256",
    )

    token = jwt.encode(
        {
            "sub": str(TEST_USER_ID),
            "iat": 1900000000,
            "exp": 4100000000,
            "type": "refresh",
        },
        TEST_SECRET,
        algorithm="HS256",
    )

    with pytest.raises(jwt.InvalidTokenError):
        security.decode_access_token(token)


def test_create_access_token_rejects_short_secret(monkeypatch):
    monkeypatch.setattr(
        security,
        "JWT_SECRET_KEY",
        "too-short",
    )

    with pytest.raises(RuntimeError):
        security.create_access_token(TEST_USER_ID)


# --------------------------------------------------
# CURRENT USER AUTHENTICATION TESTS
# --------------------------------------------------

def test_get_current_user_returns_matching_user(
    monkeypatch,
    fake_db,
    test_user,
):
    fake_db.user = test_user

    monkeypatch.setattr(
        security,
        "decode_access_token",
        lambda token: {
            "sub": str(TEST_USER_ID),
            "type": "access",
        },
    )

    user = security.get_current_user(
        token="test-token",
        db=fake_db,
    )

    assert user.id == TEST_USER_ID
    assert user.email == TEST_EMAIL


def test_get_current_user_rejects_missing_user(
    monkeypatch,
    fake_db,
):
    fake_db.user = None

    monkeypatch.setattr(
        security,
        "decode_access_token",
        lambda token: {
            "sub": str(TEST_USER_ID),
            "type": "access",
        },
    )

    with pytest.raises(HTTPException) as error:
        security.get_current_user(
            token="test-token",
            db=fake_db,
        )

    assert error.value.status_code == 401


def test_get_current_user_rejects_invalid_uuid(
    monkeypatch,
    fake_db,
):
    monkeypatch.setattr(
        security,
        "decode_access_token",
        lambda token: {
            "sub": "not-a-uuid",
            "type": "access",
        },
    )

    with pytest.raises(HTTPException) as error:
        security.get_current_user(
            token="test-token",
            db=fake_db,
        )

    assert error.value.status_code == 401


def test_get_current_user_rejects_invalid_token(
    monkeypatch,
    fake_db,
):
    def reject_token(token):
        raise jwt.InvalidTokenError("Invalid token")

    monkeypatch.setattr(
        security,
        "decode_access_token",
        reject_token,
    )

    with pytest.raises(HTTPException) as error:
        security.get_current_user(
            token="invalid-token",
            db=fake_db,
        )

    assert error.value.status_code == 401


def test_get_current_active_user_rejects_inactive_account(
    test_user,
):
    test_user.is_active = False

    with pytest.raises(HTTPException) as error:
        security.get_current_active_user(test_user)

    assert error.value.status_code == 403


def test_get_current_active_user_accepts_active_account(
    test_user,
):
    user = security.get_current_active_user(test_user)

    assert user.id == TEST_USER_ID
    assert user.is_active is True


# --------------------------------------------------
# PROTECTED API TESTS
# --------------------------------------------------

def test_document_list_requires_authentication(client):
    response = client.get("/api/v1/documents")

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


def test_decode_access_token_rejects_wrong_signing_secret(monkeypatch):
    monkeypatch.setattr(
        security,
        "JWT_SECRET_KEY",
        "another-test-secret-key-at-least-32-characters-long",
    )
    monkeypatch.setattr(security, "JWT_ALGORITHM", "HS256")

    token = security.create_access_token(TEST_USER_ID)

    monkeypatch.setattr(
        security,
        "JWT_SECRET_KEY",
        TEST_SECRET,
    )

    with pytest.raises(jwt.InvalidTokenError):
        security.decode_access_token(token)


def test_expired_token_is_rejected_by_protected_api(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        security,
        "JWT_SECRET_KEY",
        TEST_SECRET,
    )
    monkeypatch.setattr(
        security,
        "JWT_ALGORITHM",
        "HS256",
    )

    expired_token = security.create_access_token(
        TEST_USER_ID,
        expires_delta=timedelta(seconds=-10),
    )

    response = client.get(
        "/api/v1/documents",
        headers={
            "Authorization": f"Bearer {expired_token}",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == (
        "Invalid or expired authentication token."
    )
    assert response.headers["www-authenticate"] == "Bearer"


# --------------------------------------------------
# AUTHENTICATION RATE-LIMIT TESTS
# --------------------------------------------------

def test_login_rate_limit_blocks_sixth_attempt(client):
    for _ in range(5):
        response = client.post(
            "/api/v1/auth/login",
            data={
                "username": "unknown@example.com",
                "password": TEST_PASSWORD,
            },
        )

        assert response.status_code == 401

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": "unknown@example.com",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 429
    assert response.json()["detail"] == (
        "Too many requests. Please try again later."
    )
    assert int(response.headers["retry-after"]) > 0


def test_registration_rate_limit_blocks_fourth_attempt(
    client,
    monkeypatch,
):
    def reject_registration(**kwargs):
        raise ValueError("Test registration failure.")

    monkeypatch.setattr(
        auth_routes,
        "register_user",
        reject_registration,
    )

    for _ in range(3):
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": TEST_EMAIL,
                "password": TEST_PASSWORD,
            },
        )

        assert response.status_code == 409

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": TEST_EMAIL,
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 429
    assert int(response.headers["retry-after"]) > 0


def test_login_and_registration_have_separate_limits(
    client,
    monkeypatch,
):
    monkeypatch.setattr(
        auth_routes,
        "register_user",
        lambda **kwargs: (_ for _ in ()).throw(
            ValueError("Test registration failure.")
        ),
    )

    for _ in range(3):
        response = client.post(
            "/api/v1/auth/register",
            json={
                "email": TEST_EMAIL,
                "password": TEST_PASSWORD,
            },
        )

        assert response.status_code == 409

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": "unknown@example.com",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 401
