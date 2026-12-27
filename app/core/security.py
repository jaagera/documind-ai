
from datetime import datetime, timedelta, timezone
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.config import (
    JWT_SECRET_KEY,
    JWT_ALGORITHM,
    ACCESS_TOKEN_EXPIRE_MINUTES,
)
from app.db.models import User
from app.db.session import get_db


# --------------------------------------------------
# SECURITY CONFIGURATION
# --------------------------------------------------

def validate_jwt_configuration() -> None:
    """Validate JWT configuration before token operations."""

    if not JWT_SECRET_KEY or len(JWT_SECRET_KEY) < 32:
        raise RuntimeError(
            "JWT_SECRET_KEY must contain at least 32 characters."
        )

    if JWT_ALGORITHM != "HS256":
        raise RuntimeError(
            "JWT_ALGORITHM must be HS256."
        )

    if ACCESS_TOKEN_EXPIRE_MINUTES <= 0:
        raise RuntimeError(
            "ACCESS_TOKEN_EXPIRE_MINUTES must be positive."
        )


# --------------------------------------------------
# PASSWORD HASHING
# --------------------------------------------------

password_hash = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """Securely hash a user's password."""

    if not password:
        raise ValueError("Password cannot be empty.")

    return password_hash.hash(password)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """Verify a password against its stored hash."""

    if not plain_password or not hashed_password:
        return False

    try:
        return password_hash.verify(
            plain_password,
            hashed_password,
        )
    except (ValueError, TypeError):
        return False


# --------------------------------------------------
# JWT TOKEN GENERATION
# --------------------------------------------------

def create_access_token(
    subject: str | UUID,
    expires_delta: timedelta | None = None,
) -> str:
    """Generate a signed JWT access token."""

    validate_jwt_configuration()

    now = datetime.now(timezone.utc)

    expires_at = now + (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )

    payload = {
        "sub": str(subject),
        "iat": now,
        "exp": expires_at,
        "type": "access",
    }

    return jwt.encode(
        payload,
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )


# --------------------------------------------------
# JWT TOKEN DECODING
# --------------------------------------------------

def decode_access_token(token: str) -> dict:
    """Decode and validate a JWT access token."""

    validate_jwt_configuration()

    payload = jwt.decode(
        token,
        JWT_SECRET_KEY,
        algorithms=["HS256"],
        options={
            "require": ["sub", "exp", "iat", "type"],
        },
    )

    if payload.get("type") != "access":
        raise InvalidTokenError("Invalid token type.")

    return payload


# --------------------------------------------------
# OAUTH2 BEARER AUTHENTICATION
# --------------------------------------------------

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/v1/auth/login",
)


# --------------------------------------------------
# GET CURRENT AUTHENTICATED USER
# --------------------------------------------------

def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Identify the user associated with a valid JWT."""

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = decode_access_token(token)
        user_id = UUID(payload["sub"])

    except (
        InvalidTokenError,
        ValueError,
        KeyError,
        TypeError,
    ):
        raise credentials_exception from None

    user = (
        db.query(User)
        .filter(User.id == user_id)
        .first()
    )

    if user is None:
        raise credentials_exception

    return user


# --------------------------------------------------
# GET CURRENT ACTIVE USER
# --------------------------------------------------

def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """Reject accounts that have been deactivated."""

    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account is inactive.",
        )

    return current_user
