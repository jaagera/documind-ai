import logging
import secrets

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from app.core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from app.core.rate_limiter import (
    login_rate_limit,
    registration_rate_limit,
)
from app.db.models import User
from app.db.session import get_db
from app.schemas.auth import (
    RegistrationResponse,
    TokenResponse,
    UserRegister,
    UserResponse,
)
from app.services.auth_service import register_user

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)

# Generate one dummy Argon2 hash when the application starts.
# It is used when a login email does not exist, so password
# verification still takes place in that case.
_DUMMY_PASSWORD_HASH = hash_password(
    secrets.token_urlsafe(32)
)


@router.post(
    "/register",
    response_model=RegistrationResponse,
    status_code=status.HTTP_201_CREATED,
)
def register(
    payload: UserRegister,
    db: Session = Depends(get_db),
    _: None = Depends(registration_rate_limit),
):
    try:
        user = register_user(
            db=db,
            email=str(payload.email),
            password=payload.password,
        )

        return RegistrationResponse(
            message="Account created successfully.",
            user=UserResponse.model_validate(user),
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from None

    except Exception:
        logger.exception(
            "Unexpected user registration failure."
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Account registration failed. Please try again.",
        ) from None


@router.post(
    "/login",
    response_model=TokenResponse,
    dependencies=[Depends(login_rate_limit)],
)
def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    normalized_email = form_data.username.strip().lower()

    user = (
        db.query(User)
        .filter(User.email == normalized_email)
        .first()
    )

    # Always perform password verification, even when the
    # supplied email does not belong to an existing account.
    password_hash_to_check = (
        user.password_hash
        if user is not None
        else _DUMMY_PASSWORD_HASH
    )

    password_is_valid = verify_password(
        form_data.password,
        password_hash_to_check,
    )

    # Use the same response for unknown emails, incorrect
    # passwords, and inactive accounts.
    if (
        user is None
        or not password_is_valid
        or not user.is_active
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(
        subject=user.id
    )

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
    )