from fastapi import APIRouter, HTTPException

from app.schemas.chat import AskRequest, AskResponse, Source
from app.services.rag_service import answer_question

router = APIRouter(prefix="/chat", tags=["RAG Chat"])


@router.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    try:
        answer, sources = answer_question(payload.question, payload.top_k)
        return AskResponse(
            answer=answer,
            sources=[Source(**source) for source in sources],
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question processing failed: {exc}") from exc
