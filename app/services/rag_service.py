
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


def answer_question(question: str, top_k: int = None):
    """
    Retrieve relevant document chunks using hybrid search
    and generate an answer using Gemini.

    Returns:
        tuple: (answer, sources)
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add it to your .env file."
        )

    retrieval_limit = top_k if top_k is not None else TOP_K

    if (
        not isinstance(retrieval_limit, int)
        or isinstance(retrieval_limit, bool)
        or retrieval_limit < 1
    ):
        raise ValueError("top_k must be a positive integer.")

    matches = search_hybrid_chunks(
        question,
        top_k=retrieval_limit,
    )

    relevant_matches = [
        match
        for match in matches
        if (
            (
                match.get("distance") is not None
                and match["distance"] <= MAX_RETRIEVAL_DISTANCE
            )
            or "keyword" in match.get("retrieval_methods", [])
        )
    ]

    if not relevant_matches:
        return (
            "I couldn't find relevant information in your uploaded documents.",
            [],
        )

    unique_matches = []
    seen_chunks = set()

    for match in relevant_matches:
        text = match.get("text", "")

        normalized_text = " ".join(
            text.split()
        ).casefold()

        if not normalized_text or normalized_text in seen_chunks:
            continue

        seen_chunks.add(normalized_text)
        unique_matches.append(match)

    selected_matches = unique_matches[:retrieval_limit]

    if not selected_matches:
        return (
            "I couldn't find relevant information in your uploaded documents.",
            [],
        )

    context_parts = []
    sources = []

    for index, match in enumerate(selected_matches, start=1):
        metadata = match.get("metadata") or {}
        page = metadata.get("page")

        context_parts.append(
            f"[Source {index}] File: "
            f"{metadata.get('filename', 'Unknown')}; "
            f"Page: {page if page is not None else 'Not applicable'}\n"
            f"{match['text']}"
        )

        sources.append({
            "filename": metadata.get("filename", "Unknown"),
            "page": page,
            "excerpt": match["text"][:500],
            "distance": match.get("distance"),
            "retrieval_methods": match.get("retrieval_methods", []),
        })

    client = genai.Client(
        api_key=GEMINI_API_KEY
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

    answer = (response.text or "").strip()

    if not answer:
        raise RuntimeError(
            "Gemini returned an empty response. Please try again."
        )

    return answer, sources
from app.rag.vector_store import search_hybrid_chunks