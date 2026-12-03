from fastapi import APIRouter

from app.rag.vector_store import count_chunks

router = APIRouter(tags=["Health"])


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "DocuMind AI",
        "stored_chunks": count_chunks(),
    }
