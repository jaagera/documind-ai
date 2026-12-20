
from google import genai
from google.genai import types

from app.core.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    TOP_K,
    MAX_RETRIEVAL_DISTANCE,
)
from app.rag.vector_store import search_hybrid_chunks


SYSTEM_PROMPT = """
You are DocuMind AI, an intelligent document question-answering assistant.

Your job is to answer questions using documents uploaded by the user.

Rules:
1. Use only the supplied document context for factual answers.
2. Never invent information.
3. If the answer is not in the documents, clearly say so.
4. Give clear, accurate and helpful answers.
5. Reference the supplied sources when answering.
"""


def answer_question(
    question: str,
    top_k: int = None,
    *,
    user_id: str,
):
    """
    Answer questions using documents belonging exclusively
    to the authenticated user.

    Returns:
        tuple: (answer, sources)
    """

    # --------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("A valid user ID is required.")

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured."
        )

    retrieval_limit = (
        top_k if top_k is not None else TOP_K
    )

    if (
        not isinstance(retrieval_limit, int)
        or isinstance(retrieval_limit, bool)
        or retrieval_limit < 1
        or retrieval_limit > 10
    ):
        raise ValueError(
            "top_k must be between 1 and 10."
        )

    # --------------------------------------------------
    # USER-SCOPED DOCUMENT RETRIEVAL
    # --------------------------------------------------

    matches = search_hybrid_chunks(
        question,
        top_k=retrieval_limit,
        user_id=user_id,
    )

    # --------------------------------------------------
    # OWNERSHIP VERIFICATION
    # --------------------------------------------------

    # Validate EVERY retrieved result before using its content.
    # Never rely exclusively on database filtering.

    for match in matches:
        if not isinstance(match, dict):
            raise RuntimeError(
                "Invalid document retrieval result."
            )

        metadata = match.get("metadata")

        if not isinstance(metadata, dict):
            raise RuntimeError(
                "Document ownership verification failed."
            )

        if metadata.get("user_id") != user_id:
            raise RuntimeError(
                "Document ownership verification failed."
            )

    # --------------------------------------------------
    # RELEVANCE FILTERING
    # --------------------------------------------------

    relevant_matches = []

    for match in matches:
        distance = match.get("distance")
        retrieval_methods = match.get(
            "retrieval_methods",
            [],
        )

        if not isinstance(retrieval_methods, list):
            continue

        dense_relevant = (
            isinstance(distance, (int, float))
            and not isinstance(distance, bool)
            and distance <= MAX_RETRIEVAL_DISTANCE
        )

        keyword_relevant = (
            "keyword" in retrieval_methods
        )

        if dense_relevant or keyword_relevant:
            relevant_matches.append(match)

    if not relevant_matches:
        return (
            "I couldn't find relevant information in your uploaded documents.",
            [],
        )

    # --------------------------------------------------
    # REMOVE DUPLICATE CHUNKS
    # --------------------------------------------------

    unique_matches = []
    seen_chunks = set()

    for match in relevant_matches:
        text = match.get("text")

        if not isinstance(text, str):
            continue

        normalized_text = " ".join(
            text.split()
        ).casefold()

        if not normalized_text:
            continue

        if normalized_text in seen_chunks:
            continue

        seen_chunks.add(normalized_text)
        unique_matches.append(match)

    selected_matches = unique_matches[:retrieval_limit]

    if not selected_matches:
        return (
            "I couldn't find relevant information in your uploaded documents.",
            [],
        )

    # --------------------------------------------------
    # BUILD DOCUMENT CONTEXT AND SOURCES
    # --------------------------------------------------

    context_parts = []
    sources = []

    for index, match in enumerate(
        selected_matches,
        start=1,
    ):
        metadata = match["metadata"]

        # Final ownership verification immediately before
        # document content enters the generation context.

        if metadata.get("user_id") != user_id:
            raise RuntimeError(
                "Document ownership verification failed."
            )

        page = metadata.get("page")
        filename = metadata.get(
            "filename",
            "Unknown",
        )

        document_text = match["text"]

        context_parts.append(
            f"[Source {index}] "
            f"File: {filename}; "
            f"Page: {page if page is not None else 'Not applicable'}\n"
            f"{document_text}"
        )

        sources.append({
            "filename": filename,
            "page": page,
            "excerpt": document_text[:500],
            "distance": match.get("distance"),
            "retrieval_methods": match.get(
                "retrieval_methods",
                [],
            ),
        })

    # --------------------------------------------------
    # GENERATE ANSWER
    # --------------------------------------------------

    client = genai.Client(
        api_key=GEMINI_API_KEY,
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=(
            "Answer the question using the context below.\n\n"
            "DOCUMENT CONTEXT:\n\n"
            f"{chr(10).join(context_parts)}\n\n"
            f"QUESTION: {question}"
        ),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=800,
            temperature=0.2,
        ),
    )

    # --------------------------------------------------
    # VALIDATE GEMINI RESPONSE
    # --------------------------------------------------

    answer = (
        response.text or ""
    ).strip()

    if not answer:
        raise RuntimeError(
            "Gemini returned an empty response. Please try again."
        )

    return answer, sources
