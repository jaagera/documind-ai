
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.services import rag_service


def sample_match():
    """Create a fake document retrieved from ChromaDB."""
    return {
        "text": "Python is a programming language created by Guido van Rossum.",
        "metadata": {
            "filename": "python_guide.txt",
            "page": 1,
        },
        "distance": 0.15,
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


def test_missing_gemini_api_key(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "")

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        rag_service.answer_question("What is Python?")


def test_invalid_top_k(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    with pytest.raises(ValueError, match="top_k"):
        rag_service.answer_question("What is Python?", top_k=0)


def test_no_retrieved_chunks(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    search_mock = Mock(return_value=[])
    monkeypatch.setattr(rag_service, "search_chunks", search_mock)

    answer, sources = rag_service.answer_question("What is Python?")

    assert "couldn't find relevant information" in answer
    assert sources == []
    search_mock.assert_called_once()


def test_successful_answer_generation(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    search_mock = Mock(return_value=[sample_match()])
    monkeypatch.setattr(rag_service, "search_chunks", search_mock)

    fake_client = configure_fake_gemini(
        monkeypatch,
        "Python is a programming language.",
    )

    answer, sources = rag_service.answer_question(
        "What is Python?",
        top_k=3,
    )

    assert answer == "Python is a programming language."
    assert len(sources) == 1
    assert sources[0]["filename"] == "python_guide.txt"
    assert sources[0]["page"] == 1

    search_mock.assert_called_once_with(
        "What is Python?",
        top_k=9,
    )

    generation_call = fake_client.models.generate_content.call_args

    assert "Python is a programming language" in generation_call.kwargs["contents"]
    assert "What is Python?" in generation_call.kwargs["contents"]


def test_empty_gemini_response(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        Mock(return_value=[sample_match()]),
    )

    configure_fake_gemini(monkeypatch, "")

    with pytest.raises(RuntimeError, match="empty response"):
        rag_service.answer_question("What is Python?")


def test_irrelevant_chunks_are_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    irrelevant_match = sample_match()
    irrelevant_match["distance"] = 0.84

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        Mock(return_value=[irrelevant_match]),
    )

    answer, sources = rag_service.answer_question(
        "What is my first RAG project?"
    )

    assert "couldn't find relevant information" in answer
    assert sources == []


def test_relevant_chunks_are_kept(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    relevant_match = sample_match()
    relevant_match["distance"] = 0.25

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        Mock(return_value=[relevant_match]),
    )

    configure_fake_gemini(
        monkeypatch,
        "Python is a programming language.",
    )

    answer, sources = rag_service.answer_question("What is Python?")

    assert answer == "Python is a programming language."
    assert len(sources) == 1


def test_empty_question_is_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.answer_question("")


def test_whitespace_question_is_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_service.answer_question("   ")


def test_invalid_negative_top_k_is_rejected(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    with pytest.raises(ValueError, match="top_k"):
        rag_service.answer_question("What is Python?", top_k=-1)


def test_irrelevant_chunks_never_reach_gemini(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    irrelevant_match = sample_match()
    irrelevant_match["distance"] = 0.90

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        Mock(return_value=[irrelevant_match]),
    )

    fake_client = Mock()

    monkeypatch.setattr(
        rag_service.genai,
        "Client",
        lambda **kwargs: fake_client,
    )

    answer, sources = rag_service.answer_question(
        "What is quantum computing?"
    )

    assert "couldn't find relevant information" in answer
    assert sources == []

    fake_client.models.generate_content.assert_not_called()


def test_candidate_pool_is_larger_than_final_result(monkeypatch):
    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    search_mock = Mock(return_value=[sample_match()])
    monkeypatch.setattr(rag_service, "search_chunks", search_mock)

    configure_fake_gemini(
        monkeypatch,
        "Python is a programming language.",
    )

    rag_service.answer_question("What is Python?", top_k=3)

    search_mock.assert_called_once_with(
        "What is Python?",
        top_k=9,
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
    }

    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        Mock(return_value=[first, duplicate]),
    )

    configure_fake_gemini(
        monkeypatch,
        "Python is a programming language.",
    )

    answer, sources = rag_service.answer_question(
        "What is Python?",
        top_k=2,
    )

    assert answer == "Python is a programming language."
    assert len(sources) == 1
    assert sources[0]["filename"] == "python_guide.txt"



def test_distinct_chunks_are_preserved(monkeypatch):
    first = sample_match()

    second = {
        "text": "Machine learning allows computers to learn from data.",
        "metadata": {
            "filename": "machine_learning.txt",
            "page": 2,
        },
        "distance": 0.20,
    }

    monkeypatch.setattr(rag_service, "GEMINI_API_KEY", "fake-api-key")

    monkeypatch.setattr(
        rag_service,
        "search_chunks",
        Mock(return_value=[first, second]),
    )

    configure_fake_gemini(
        monkeypatch,
        "The documents discuss Python and machine learning.",
    )

    answer, sources = rag_service.answer_question(
        "Explain these topics.",
        top_k=2,
    )

    assert len(sources) == 2
    assert sources[0]["filename"] == "python_guide.txt"
    assert sources[1]["filename"] == "machine_learning.txt"
