
import ipaddress
import math
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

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


def _cors_origins_env(
    name: str,
    default: str,
) -> list[str]:
    """Read and validate comma-separated CORS origins."""
    value = os.getenv(name, default)

    origins = [
        origin.strip()
        for origin in value.split(",")
        if origin.strip()
    ]

    if not origins:
        raise ValueError(
            f"{name} must contain at least one valid origin."
        )

    validated_origins = []

    for origin in origins:
        if origin == "*" or "\\" in origin:
            raise ValueError(
                f"{name} must contain explicit valid origins."
            )

        try:
            parsed = urlsplit(origin)

            # Reject an explicitly supplied but empty port.
            if parsed.netloc.endswith(":"):
                raise ValueError("Invalid empty port")

            hostname = parsed.hostname

            if parsed.port is not None:
                if not 1 <= parsed.port <= 65535:
                    raise ValueError("Invalid port")

            if not hostname:
                raise ValueError("Missing hostname")

            if any(character.isspace() for character in origin):
                raise ValueError("Whitespace in origin")

            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.netloc
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("Invalid origin structure")

            # Validate IP addresses or DNS hostnames.
            try:
                ipaddress.ip_address(hostname)
            except ValueError:
                ascii_hostname = hostname.encode("idna").decode("ascii")
                hostname_labels = ascii_hostname.rstrip(".").split(".")

                if (
                    len(ascii_hostname) > 254
                    or not hostname_labels
                    or any(
                        not re.fullmatch(
                            r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?",
                            label,
                        )
                        for label in hostname_labels
                    )
                ):
                    raise ValueError("Invalid hostname")

        except (ValueError, UnicodeError) as exc:
            raise ValueError(
                f"{name} contains an invalid origin: {origin!r}"
            ) from exc

        normalized_origin = origin.rstrip("/")

        if normalized_origin not in validated_origins:
            validated_origins.append(normalized_origin)

    return validated_origins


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

MAX_PDF_PAGES = _positive_int_env(
    "MAX_PDF_PAGES",
    "200",
)

MAX_EXTRACTED_TEXT_SIZE = _positive_int_env(
    "MAX_EXTRACTED_TEXT_SIZE",
    "5242880",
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


# --------------------------------------------------
# CORS
# --------------------------------------------------

CORS_ORIGINS = _cors_origins_env(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
)


# --------------------------------------------------
# AUTHENTICATION / JWT
# --------------------------------------------------

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "").strip()

JWT_ALGORITHM = os.getenv(
    "JWT_ALGORITHM",
    "HS256",
).strip()

ACCESS_TOKEN_EXPIRE_MINUTES = _positive_int_env(
    "ACCESS_TOKEN_EXPIRE_MINUTES",
    "30",
)

if not JWT_SECRET_KEY:
    raise ValueError(
        "JWT_SECRET_KEY must be configured."
    )

if len(JWT_SECRET_KEY) < 32:
    raise ValueError(
        "JWT_SECRET_KEY must contain at least 32 characters."
    )

if JWT_ALGORITHM != "HS256":
    raise ValueError(
        "JWT_ALGORITHM must be HS256."
    )
