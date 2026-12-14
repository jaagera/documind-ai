
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.config import APP_NAME
from app.rag.vector_store import count_chunks


router = APIRouter(tags=["Health"])


def _check_readiness(
    status: str,
    request: Request,
):
    """
    Check vector database availability and startup reconciliation.

    The legacy health response remains unchanged when the service is healthy.
    """

    try:
        stored_chunks = count_chunks()

    except Exception:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "service": APP_NAME,
                "detail": "Vector database is unavailable.",
            },
        )

    reconciliation = getattr(
        request.app.state,
        "storage_reconciliation",
        None,
    )

    if (
        not isinstance(reconciliation, dict)
        or reconciliation.get("status") != "healthy"
    ):
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "service": APP_NAME,
                "detail": (
                    "Document storage reconciliation is unavailable "
                    "or detected inconsistencies."
                ),
            },
        )

    return {
        "status": status,
        "service": APP_NAME,
        "stored_chunks": stored_chunks,
    }


@router.get("/health/live")
def liveness_check():
    """Confirm that the application process is running."""
    return {
        "status": "alive",
        "service": APP_NAME,
    }


@router.get("/health/ready")
def readiness_check(request: Request):
    """Confirm that storage and the vector database are healthy."""
    return _check_readiness(
        "ready",
        request,
    )


@router.get("/health")
def health_check(request: Request):
    """Preserve the original health endpoint for compatibility."""
    return _check_readiness(
        "healthy",
        request,
    )
