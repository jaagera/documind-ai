
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import auth, chat, documents, health
from app.core.config import (
    APP_NAME,
    APP_VERSION,
    CORS_ORIGINS,
)
from app.services.storage_reconciliation import reconcile_storage


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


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

# Frontend static assets
app.mount(
    "/css",
    StaticFiles(directory=str(FRONTEND_DIR / "css")),
    name="frontend-css",
)

app.mount(
    "/js",
    StaticFiles(directory=str(FRONTEND_DIR / "js")),
    name="frontend-js",
)

# API routes
app.include_router(health.router, prefix="/api/v1")
app.include_router(auth.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1")


@app.get("/", include_in_schema=False)
def root():
    return FileResponse(FRONTEND_DIR / "index.html")
