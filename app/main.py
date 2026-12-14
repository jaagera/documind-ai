
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, documents, health
from app.core.config import (
    APP_NAME,
    APP_VERSION,
    CORS_ORIGINS,
)


app = FastAPI(
    title=APP_NAME,
    description=(
        "An intelligent document assistant using Retrieval-Augmented Generation (RAG). "
        "Upload PDF/TXT documents and ask questions grounded in their contents."
    ),
    version=APP_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(documents.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "message": "Welcome to DocuMind AI",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
