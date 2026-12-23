
TEST_USER_ID = "00000000-0000-4000-8000-000000000001"

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.services import rag_service


def sample_match():
    """Create a fake dense-search result."""
    return {
        "id": "chunk-1",
        "text": "Python is a programming language created by Guido van Rossum.",
        "metadata": {
            "filename": "python_guide.txt",
            "page": 1,
            "user_id": TEST_USER_ID,
        },
        "distance": 0.15,
        "hybrid_score": 0.032,
        "retrieval_methods": ["dense"],
    }


def sample_keyword_match():
    """Create a fake keyword-only search result."""
    return {
        "id": "chunk-2",
        "text": "Retrieval-Augmented Generation combines retrieval and generation.",
        "metadata": {
            "filename": "rag_guide.txt",
            "page": 2,
            "user_id": TEST_USER_ID,
        },
        "distance": None,
        "hybrid_score": 0.031,
        "retrieval_methods": ["keyword"],
    }


def configure_fake_gemini(monkeypatch, response_text):
    """Configure a fake Gemini client for testing."""
    fake_client = Mock()

    fake_client.models.generate_content.return_value = SimpleNamespace(
        text=response_text
    )

    monkeypatch.setattr(
        rag_service.genai,
        "Client",
        lambda **kwargs: fake_client,
    )

    return fake_client


def configure_fake_search(monkeypatch, results):
    """Configure the hybrid retrieval mock."""
    search_mock = Mock(return_value=results)

    monkeypatch.setattr(
        rag_service,
        "search_hybrid_chunks",
        search_mock,
    )

    return search_mock


def test_missing_gemini_api_key(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "")

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        rag_service.answer_question(
            "What is Python?",
            user_id=TEST_USER_ID,
        )


def test_invalid_top_k(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    with pytest.raises(ValueError, match="top_k"):
        rag_service.answer_question(
            "What is Python?",
            top_k=0,
            user_id=TEST_USER_ID,
        )


def test_boolean_top_k_is_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    with pytest.raises(ValueError, match="top_k"):
        rag_service.answer_question(
            "What is Python?",
            top_k=True,
            user_id=TEST_USER_ID,
        )


def test_no_retrieved_chunks(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    search_mock = configure_fake_search(monkeypatch, [])

    answer, sources = rag_service.answer_question(
        "What is Python?",
        user_id=TEST_USER_ID,
    )

    assert "couldn't find relevant information" in answer
    assert sources == []

    search_mock.assert_called_once_with(
        "What is Python?",
        top_k=rag_service.TOP_K,
        user_id=TEST_USER_ID,
    )


def test_successful_answer_generation(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    search_mock = configure_fake_search(
        monkeypatch,
        [sample_match()],
    )

    fake_client = configure_fake_gemini(
        monkeypatch,
        "Python is a programming language.",
    )

    answer, sources = rag_service.answer_question(
        "What is Python?",
        top_k=3,
        user_id=TEST_USER_ID,
    )

    assert answer == "Python is a programming language."
    assert len(sources) == 1
    assert sources[0]["filename"] == "python_guide.txt"
    assert sources[0]["page"] == 1
    assert sources[0]["retrieval_methods"] == ["dense"]

    search_mock.assert_called_once_with(
        "What is Python?",
        top_k=3,
        user_id=TEST_USER_ID,
    )

    generation_call = fake_client.models.generate_content.call_args

    assert "Python is a programming language" in generation_call.kwargs["contents"]
    assert "What is Python?" in generation_call.kwargs["contents"]


def test_empty_gemini_response(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    configure_fake_search(monkeypatch, [sample_match()])

    configure_fake_gemini(monkeypatch, "")

    with pytest.raises(RuntimeError, match="empty response"):
        rag_service.answer_question(
            "What is Python?",
            user_id=TEST_USER_ID,
        )


def test_irrelevant_chunks_are_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    irrelevant_match = sample_match()
    irrelevant_match["distance"] = 0.84

    configure_fake_search(monkeypatch, [irrelevant_match])

    answer, sources = rag_service.answer_question(
        "What is my first RAG project?",
        user_id=TEST_USER_ID,
    )

    assert "couldn't find relevant information" in answer
    assert sources == []


def test_relevant_chunks_are_kept(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    relevant_match = sample_match()
    relevant_match["distance"] = 0.25

    configure_fake_search(monkeypatch, [relevant_match])

    configure_fake_gemini(
        monkeypatch,
        "Python is a programming language.",
    )

    answer, sources = rag_service.answer_question(
        "What is Python?",
        user_id=TEST_USER_ID,
    )

    assert answer == "Python is a programming language."
    assert len(sources) == 1


def test_keyword_only_matches_are_kept(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    configure_fake_search(
        monkeypatch,
        [sample_keyword_match()],
    )

    configure_fake_gemini(
        monkeypatch,
        "RAG combines retrieval and generation.",
    )

    answer, sources = rag_service.answer_question(
        "What is RAG?",
        user_id=TEST_USER_ID,
    )

    assert answer == "RAG combines retrieval and generation."
    assert len(sources) == 1
    assert sources[0]["filename"] == "rag_guide.txt"
    assert sources[0]["distance"] is None
    assert sources[0]["retrieval_methods"] == ["keyword"]


def test_keyword_only_match_without_keyword_method_is_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    invalid_match = sample_keyword_match()
    invalid_match["retrieval_methods"] = []

    configure_fake_search(monkeypatch, [invalid_match])

    answer, sources = rag_service.answer_question(
        "What is RAG?",
        user_id=TEST_USER_ID,
    )

    assert "couldn't find relevant information" in answer
    assert sources == []


def test_empty_question_is_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.answer_question(
            "",
            user_id=TEST_USER_ID,
        )


def test_whitespace_question_is_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.answer_question(
            "   ",
            user_id=TEST_USER_ID,
        )


def test_invalid_negative_top_k_is_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    with pytest.raises(ValueError, match="top_k"):
        rag_service.answer_question(
            "What is Python?",
            top_k=-1,
            user_id=TEST_USER_ID,
        )


def test_irrelevant_chunks_never_reach_gemini(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    irrelevant_match = sample_match()
    irrelevant_match["distance"] = 0.90

    configure_fake_search(monkeypatch, [irrelevant_match])

    fake_client = Mock()

    monkeypatch.setattr(
        rag_service.genai,
        "Client",
        lambda **kwargs: fake_client,
    )

    answer, sources = rag_service.answer_question(
        "What is quantum computing?",
        user_id=TEST_USER_ID,
    )

    assert "couldn't find relevant information" in answer
    assert sources == []

    fake_client.models.generate_content.assert_not_called()


def test_candidate_pool_is_expanded_inside_hybrid_search(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    search_mock = configure_fake_search(
        monkeypatch,
        [sample_match()],
    )

    configure_fake_gemini(
        monkeypatch,
        "Python is a programming language.",
    )

    rag_service.answer_question(
        "What is Python?",
        top_k=3,
        user_id=TEST_USER_ID,
    )

    search_mock.assert_called_once_with(
        "What is Python?",
        top_k=3,
        user_id=TEST_USER_ID,
    )


def test_duplicate_chunks_are_not_selected_twice(monkeypatch):
    first = sample_match()

    duplicate = sample_match()
    duplicate["text"] = (
        "  PYTHON IS A PROGRAMMING LANGUAGE "
        "CREATED BY GUIDO VAN ROSSUM.  "
    )
    duplicate["metadata"] = {
        "filename": "another_file.txt",
        "page": 2,
        "user_id": TEST_USER_ID,
    }

    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    configure_fake_search(
        monkeypatch,
        [first, duplicate],
    )

    configure_fake_gemini(
        monkeypatch,
        "Python is a programming language.",
    )

    answer, sources = rag_service.answer_question(
        "What is Python?",
        top_k=2,
        user_id=TEST_USER_ID,
    )

    assert answer == "Python is a programming language."
    assert len(sources) == 1
    assert sources[0]["filename"] == "python_guide.txt"


def test_distinct_chunks_are_preserved(monkeypatch):
    first = sample_match()

    second = {
        "id": "chunk-2",
        "text": "Machine learning allows computers to learn from data.",
        "metadata": {
            "filename": "machine_learning.txt",
            "page": 2,
            "user_id": TEST_USER_ID,
        },
        "distance": 0.20,
        "hybrid_score": 0.030,
        "retrieval_methods": ["dense"],
    }

    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    configure_fake_search(
        monkeypatch,
        [first, second],
    )

    configure_fake_gemini(
        monkeypatch,
        "The documents discuss Python and machine learning.",
    )

    answer, sources = rag_service.answer_question(
        "Explain these topics.",
        top_k=2,
        user_id=TEST_USER_ID,
    )

    assert len(sources) == 2
    assert sources[0]["filename"] == "python_guide.txt"
    assert sources[1]["filename"] == "machine_learning.txt"

def test_rag_rejects_another_users_document(monkeypatch):
    monkeypatch.setattr(
        rag_service,
        "GEMINI_API_KEY",
        "fake-api-key",
    )

    foreign_match = sample_match()
    foreign_match["metadata"]["user_id"] = (
        "00000000-0000-4000-8000-000000000002"
    )

    configure_fake_search(
        monkeypatch,
        [foreign_match],
    )

    fake_client = Mock()

    monkeypatch.setattr(
        rag_service.genai,
        "Client",
        lambda **kwargs: fake_client,
    )

    with pytest.raises(
        RuntimeError,
        match="ownership verification failed",
    ):
        rag_service.answer_question(
            "What is Python?",
            user_id=TEST_USER_ID,
        )

    fake_client.models.generate_content.assert_not_called()
