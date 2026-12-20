
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from app.core.security import hash_password
from app.db.models import User


def register_user(
    db: Session,
    email: str,
    password: str,
) -> User:
    """
    Create a new user account.

    Passwords are hashed before being stored.
    Email addresses are normalized to lowercase.
    """

    normalized_email = email.strip().lower()

    existing_user = (
        db.query(User)
        .filter(User.email == normalized_email)
        .first()
    )

    if existing_user:
        raise ValueError(
            "An account with this email already exists."
        )

    user = User(
        email=normalized_email,
        password_hash=hash_password(password),
        is_active=True,
    )

    try:
        db.add(user)
        db.commit()
        db.refresh(user)

        return user

    except IntegrityError:
        db.rollback()

        raise ValueError(
            "An account with this email already exists."
        ) from None

    except Exception:
        db.rollback()
        raise
