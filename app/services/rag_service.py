
from google import genai
from google.genai import types

from app.core.config import GEMINI_API_KEY, GEMINI_MODEL, TOP_K
from app.rag.vector_store import search_chunks


# Maximum accepted cosine distance.
# Lower distances indicate more relevant matches.
MAX_RETRIEVAL_DISTANCE = 0.65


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
    Retrieve relevant document chunks and generate an answer using Gemini.

    Returns:
        tuple: (answer, sources)
    """

    if not question or not question.strip():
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

    # Retrieve document chunks.
    matches = search_chunks(
        question,
        top_k=retrieval_limit,
    )

    # Keep only chunks with a known, acceptable distance.
    matches = [
        match
        for match in matches
        if (
            match.get("distance") is not None
            and match["distance"] <= MAX_RETRIEVAL_DISTANCE
        )
    ]

    # Stop if no relevant document chunks were found.
    if not matches:
        return (
            "I couldn't find relevant information in your uploaded documents.",
            [],
        )

    context_parts = []
    sources = []

    # Prepare document context and source references.
    for index, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        page = metadata.get("page") or None

        context_parts.append(
            f"[Source {index}] File: "
            f"{metadata.get('filename', 'Unknown')}; "
            f"Page: {page or 'Not applicable'}\n"
            f"{match['text']}"
        )

        sources.append({
            "filename": metadata.get("filename", "Unknown"),
            "page": page,
            "excerpt": match["text"][:500],
            "distance": match["distance"],
        })

    # Initialize Gemini.
    client = genai.Client(api_key=GEMINI_API_KEY)

    # Generate an answer using retrieved document context.
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=(
            "Answer the question using the context below.\n\n"
            f"DOCUMENT CONTEXT:\n\n{chr(10).join(context_parts)}\n\n"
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

