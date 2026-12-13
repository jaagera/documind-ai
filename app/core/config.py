import os
from pathlib import Path

from dotenv import load_dotenv


# --------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")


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

GEMINI_EMBEDDING_DIMENSIONS = int(
    os.getenv("GEMINI_EMBEDDING_DIMENSIONS", "768")
)

EMBEDDING_BATCH_SIZE = int(
    os.getenv("EMBEDDING_BATCH_SIZE", "32")
)


# --------------------------------------------------
# DOCUMENT PROCESSING
# --------------------------------------------------

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

MAX_UPLOAD_SIZE = int(
    os.getenv("MAX_UPLOAD_SIZE", "10485760")
)


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

TOP_K = int(os.getenv("TOP_K", "4"))

MAX_RETRIEVAL_DISTANCE = float(
    os.getenv("MAX_RETRIEVAL_DISTANCE", "0.75")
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

# Compatibility alias for any older integrations.
COLLECTION_NAME = GEMINI_COLLECTION_NAME


# --------------------------------------------------
# DOCUMENT STORAGE
# --------------------------------------------------

STORAGE_DIR = Path(
    os.getenv("STORAGE_DIR", str(BASE_DIR / "storage"))
)

UPLOAD_DIR = Path(
    os.getenv("UPLOAD_DIR", str(STORAGE_DIR / "uploads"))
)