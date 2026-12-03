import pytest

from app.rag.chunker import split_text


def test_empty_text_returns_no_chunks():
    assert split_text("") == []


def test_whitespace_text_returns_no_chunks():
    assert split_text("   \n  ") == []


def test_short_text_returns_one_chunk():
    assert split_text("hello world", chunk_size=20, overlap=2) == [
        "hello world"
    ]


def test_long_text_is_split():
    chunks = split_text(
        "one two three four five six seven eight",
        chunk_size=15,
        overlap=3,
    )

    assert len(chunks) > 1
    assert all(chunks)


def test_invalid_chunk_size_is_rejected():
    with pytest.raises(ValueError):
        split_text("some text", chunk_size=0)


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        split_text("some text", chunk_size=10, overlap=10)


def test_negative_overlap_is_rejected():
    with pytest.raises(ValueError):
        split_text("some text", chunk_size=10, overlap=-1)
def test_chunks_preserve_character_overlap():
    text = "one two three four five six seven eight"

    chunks = split_text(text, chunk_size=15, overlap=3)

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:]):
        assert current.startswith(previous[-3:])
