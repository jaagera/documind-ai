from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, documents, health

app = FastAPI(
    title="DocuMind AI",
    description=(
        "An intelligent document assistant using Retrieval-Augmented Generation (RAG). "
        "Upload PDF/TXT documents and ask questions grounded in their contents."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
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
