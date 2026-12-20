
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import auth, chat, documents, health
from app.core.config import (
    APP_NAME,
    APP_VERSION,
    CORS_ORIGINS,
)
from app.services.storage_reconciliation import reconcile_storage


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """
    Reconcile persistent document storage once during application startup.

    Startup continues if reconciliation fails so that liveness remains
    available and readiness can report the storage problem.
    """

    try:
        report = reconcile_storage()

        application.state.storage_reconciliation = report

        if report["status"] == "healthy":
            logger.info(
                "Storage reconciliation completed successfully. "
                "Documents checked: %s. Vector chunks checked: %s.",
                report["documents_checked"],
                report["vector_chunks_checked"],
            )
        else:
            logger.error(
                "Storage reconciliation detected %s issue(s).",
                report["issues_count"],
            )

    except Exception:
        logger.exception(
            "Storage reconciliation failed during application startup."
        )

        application.state.storage_reconciliation = {
            "status": "error",
            "issues_count": 0,
            "issues": [],
        }

    yield


app = FastAPI(
    title=APP_NAME,
    description=(
        "An intelligent document assistant using Retrieval-Augmented Generation (RAG). "
        "Upload PDF/TXT documents and ask questions grounded in their contents."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)

# Before startup, readiness must not assume storage is healthy.
app.state.storage_reconciliation = {
    "status": "not_run",
    "issues_count": 0,
    "issues": [],
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(auth.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "message": "Welcome to DocuMind AI",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
