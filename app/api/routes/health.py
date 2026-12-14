from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.config import APP_NAME
from app.rag.vector_store import count_chunks

router = APIRouter(tags=["Health"])


def _check_readiness(status: str):
    """Check whether the vector database is accessible."""
    try:
        stored_chunks = count_chunks()

        return {
            "status": status,
            "service": APP_NAME,
            "stored_chunks": stored_chunks,
        }

    except Exception:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "service": APP_NAME,
                "detail": "Vector database is unavailable.",
            },
        )


@router.get("/health/live")
def liveness_check():
    """Confirm that the application process is running."""
    return {
        "status": "alive",
        "service": APP_NAME,
    }


@router.get("/health/ready")
def readiness_check():
    """Confirm that the application can access its vector database."""
    return _check_readiness("ready")


@router.get("/health")
def health_check():
    """Preserve the original health endpoint for compatibility."""
    return _check_readiness("healthy")
