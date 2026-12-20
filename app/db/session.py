
import os

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import BASE_DIR

# --------------------------------------------------
# DATABASE CONFIGURATION
# --------------------------------------------------

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is missing. Configure it in your .env file."
    )

try:
    database_url = make_url(DATABASE_URL)

    if database_url.drivername in ("postgres", "postgresql"):
        database_url = database_url.set(
            drivername="postgresql+psycopg"
        )

    if database_url.drivername != "postgresql+psycopg":
        raise ValueError("Unsupported database driver.")

except (ValueError, TypeError) as exc:
    raise RuntimeError(
        "DATABASE_URL has an invalid PostgreSQL configuration."
    ) from exc


# --------------------------------------------------
# SQLALCHEMY ENGINE
# --------------------------------------------------

engine = create_engine(
    database_url,
    pool_pre_ping=True,
    pool_size=3,
    max_overflow=2,
    pool_timeout=30,
    connect_args={
        "connect_timeout": 10,
    },
)

# --------------------------------------------------
# DATABASE SESSIONS
# --------------------------------------------------

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)

# --------------------------------------------------
# ORM BASE
# --------------------------------------------------

Base = declarative_base()


# --------------------------------------------------
# DATABASE DEPENDENCY
# --------------------------------------------------

def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()


# --------------------------------------------------
# CONNECTION TEST
# --------------------------------------------------

def check_database_connection():
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT 1")
        )

        return result.scalar_one() == 1
