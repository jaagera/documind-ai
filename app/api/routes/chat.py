
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.security import get_current_active_user
from app.db.models import User
from app.schemas.chat import AskRequest, AskResponse, Source
from app.services.rag_service import answer_question

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["RAG Chat"],
)


@router.post(
    "/ask",
    response_model=AskResponse,
)
def ask_question(
    payload: AskRequest,
    current_user: User = Depends(get_current_active_user),
):
    try:
        answer, sources = answer_question(
            payload.question,
            payload.top_k,
            user_id=str(current_user.id),
        )

        return AskResponse(
            answer=answer,
            sources=[
                Source(**source)
                for source in sources
            ],
        )

    except ValueError:
        logger.exception(
            "Invalid chat request or value error during processing."
        )

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid question or request parameters.",
        ) from None

    except RuntimeError:
        logger.exception(
            "RAG service failed while processing a chat request."
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The AI service is temporarily unavailable. "
                "Please try again."
            ),
        ) from None

    except Exception:
        logger.exception(
            "Unexpected failure while processing a chat request."
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Question processing failed. Please try again.",
        ) from None
