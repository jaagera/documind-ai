import math
import os
from pathlib import Path

from dotenv import load_dotenv


# --------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")


# --------------------------------------------------
# CONFIGURATION VALIDATION HELPERS
# --------------------------------------------------

def _positive_int_env(name: str, default: str) -> int:
    """Read an environment variable that must be a positive integer."""
    value = os.getenv(name, default)

    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a valid positive integer. "
            f"Received: {value!r}"
        ) from exc

    if parsed <= 0:
        raise ValueError(
            f"{name} must be greater than zero. "
            f"Received: {parsed}"
        )

    return parsed


def _non_negative_int_env(name: str, default: str) -> int:
    """Read an environment variable that must be zero or greater."""
    value = os.getenv(name, default)

    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a valid non-negative integer. "
            f"Received: {value!r}"
        ) from exc

    if parsed < 0:
        raise ValueError(
            f"{name} must be zero or greater. "
            f"Received: {parsed}"
        )

    return parsed


def _float_env(name: str, default: str) -> float:
    """Read an environment variable as a finite float."""
    value = os.getenv(name, default)

    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a valid number. "
            f"Received: {value!r}"
        ) from exc

    if not math.isfinite(parsed):
        raise ValueError(
            f"{name} must be a finite number. "
            f"Received: {value!r}"
        )

    return parsed


# --------------------------------------------------
# APPLICATION
# --------------------------------------------------

APP_NAME = "DocuMind AI"
APP_VERSION = "1.0.0"


# --------------------------------------------------
# GEMINI
# --------------------------------------------------

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.1-flash-lite",
)

GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001",
)

GEMINI_EMBEDDING_DIMENSIONS = _positive_int_env(
    "GEMINI_EMBEDDING_DIMENSIONS",
    "768",
)

EMBEDDING_BATCH_SIZE = _positive_int_env(
    "EMBEDDING_BATCH_SIZE",
    "32",
)


# --------------------------------------------------
# DOCUMENT PROCESSING
# --------------------------------------------------

CHUNK_SIZE = _positive_int_env(
    "CHUNK_SIZE",
    "800",
)

CHUNK_OVERLAP = _non_negative_int_env(
    "CHUNK_OVERLAP",
    "150",
)

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        "CHUNK_OVERLAP must be smaller than CHUNK_SIZE. "
        f"Received overlap={CHUNK_OVERLAP}, "
        f"chunk_size={CHUNK_SIZE}."
    )

MAX_UPLOAD_SIZE = _positive_int_env(
    "MAX_UPLOAD_SIZE",
    "10485760",
)


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

TOP_K = _positive_int_env(
    "TOP_K",
    "4",
)

MAX_RETRIEVAL_DISTANCE = _float_env(
    "MAX_RETRIEVAL_DISTANCE",
    "0.75",
)

if not 0.0 <= MAX_RETRIEVAL_DISTANCE <= 2.0:
    raise ValueError(
        "MAX_RETRIEVAL_DISTANCE must be between 0 and 2. "
        f"Received: {MAX_RETRIEVAL_DISTANCE}."
    )


# --------------------------------------------------
# VECTOR DATABASE
# --------------------------------------------------

CHROMA_DIR = os.getenv(
    "CHROMA_DIR",
    str(BASE_DIR / "chroma_db"),
)

GEMINI_COLLECTION_NAME = os.getenv(
    "GEMINI_COLLECTION_NAME",
    "documind_gemini_documents",
)

# Compatibility alias for older integrations.
COLLECTION_NAME = GEMINI_COLLECTION_NAME


# --------------------------------------------------
# DOCUMENT STORAGE
# --------------------------------------------------

STORAGE_DIR = Path(
    os.getenv(
        "STORAGE_DIR",
        str(BASE_DIR / "storage"),
    )
)

UPLOAD_DIR = Path(
    os.getenv(
        "UPLOAD_DIR",
        str(STORAGE_DIR / "uploads"),
    )
)
