import os
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_config_import(environment_overrides):
    """Import configuration in a fresh Python process."""
    environment = os.environ.copy()
    environment.update(environment_overrides)

    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import app.core.config",
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "setting,value",
    [
        ("GEMINI_EMBEDDING_DIMENSIONS", "0"),
        ("GEMINI_EMBEDDING_DIMENSIONS", "-1"),
        ("GEMINI_EMBEDDING_DIMENSIONS", "invalid"),
        ("EMBEDDING_BATCH_SIZE", "0"),
        ("EMBEDDING_BATCH_SIZE", "-1"),
        ("EMBEDDING_BATCH_SIZE", "invalid"),
        ("CHUNK_SIZE", "0"),
        ("CHUNK_SIZE", "-1"),
        ("CHUNK_SIZE", "invalid"),
        ("MAX_UPLOAD_SIZE", "0"),
        ("MAX_UPLOAD_SIZE", "-1"),
        ("MAX_UPLOAD_SIZE", "invalid"),
        ("TOP_K", "0"),
        ("TOP_K", "-1"),
        ("TOP_K", "invalid"),
        ("MAX_PDF_PAGES", "0"),
        ("MAX_PDF_PAGES", "-1"),
        ("MAX_PDF_PAGES", "invalid"),
        ("MAX_EXTRACTED_TEXT_SIZE", "0"),
        ("MAX_EXTRACTED_TEXT_SIZE", "-1"),
        ("MAX_EXTRACTED_TEXT_SIZE", "invalid"),
    ],
)
def test_invalid_positive_integer_configuration_is_rejected(
    setting,
    value,
):
    result = run_config_import({setting: value})

    assert result.returncode != 0
    assert setting in result.stderr


@pytest.mark.parametrize(
    "overlap",
    [
        "-1",
        "800",
        "801",
        "invalid",
    ],
)
def test_invalid_chunk_overlap_is_rejected(overlap):
    result = run_config_import(
        {
            "CHUNK_SIZE": "800",
            "CHUNK_OVERLAP": overlap,
        }
    )

    assert result.returncode != 0
    assert "CHUNK_OVERLAP" in result.stderr


def test_zero_chunk_overlap_is_valid():
    result = run_config_import(
        {
            "CHUNK_SIZE": "800",
            "CHUNK_OVERLAP": "0",
        }
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "distance",
    [
        "invalid",
        "nan",
        "inf",
        "-inf",
        "-0.1",
        "2.1",
        "1e9999",
    ],
)
def test_invalid_retrieval_distance_is_rejected(distance):
    result = run_config_import(
        {
            "MAX_RETRIEVAL_DISTANCE": distance,
        }
    )

    assert result.returncode != 0
    assert "MAX_RETRIEVAL_DISTANCE" in result.stderr


@pytest.mark.parametrize(
    "distance",
    [
        "0",
        "0.75",
        "2",
    ],
)
def test_valid_retrieval_distance_boundaries_are_accepted(distance):
    result = run_config_import(
        {
            "MAX_RETRIEVAL_DISTANCE": distance,
        }
    )

    assert result.returncode == 0, result.stderr


def test_valid_configuration_import_succeeds():
    result = run_config_import(
        {
            "GEMINI_EMBEDDING_DIMENSIONS": "768",
            "EMBEDDING_BATCH_SIZE": "32",
            "CHUNK_SIZE": "800",
            "CHUNK_OVERLAP": "150",
            "MAX_UPLOAD_SIZE": "10485760",
            "TOP_K": "4",
            "MAX_RETRIEVAL_DISTANCE": "0.75",
            "MAX_PDF_PAGES": "200",
            "MAX_EXTRACTED_TEXT_SIZE": "5242880",
        }
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "origins,expected",
    [
        (
            "https://example.com",
            ["https://example.com"],
        ),
        (
            "https://example.com,https://app.example.com",
            [
                "https://example.com",
                "https://app.example.com",
            ],
        ),
        (
            " https://example.com , https://app.example.com ",
            [
                "https://example.com",
                "https://app.example.com",
            ],
        ),
        (
            "https://example.com,https://example.com",
            ["https://example.com"],
        ),
        (
            "https://example.com/,https://app.example.com/",
            [
                "https://example.com",
                "https://app.example.com",
            ],
        ),
    ],
)
def test_valid_cors_origins_are_accepted(origins, expected):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from app.core.config import CORS_ORIGINS; "
                "print(repr(CORS_ORIGINS))"
            ),
        ],
        cwd=PROJECT_ROOT,
        env={
            **os.environ,
            "CORS_ORIGINS": origins,
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == repr(expected)


@pytest.mark.parametrize(
    "origins",
    [
        "",
        " , ",
        "*",
        "https://example.com,*",
        "ftp://example.com",
        "example.com",
        "https://",
        "https://example.com/path",
        "https://example.com?query=1",
        "https://user:password@example.com",
        "https://example.com:invalid",
        "https://example.com:99999",
        "https://exa mple.com",
        "https://example.com\\@evil.com",
        "https://[invalid-ipv6]",
        "https://example.com:",
    ],
)
def test_invalid_cors_origins_are_rejected(origins):
    result = run_config_import(
        {
            "CORS_ORIGINS": origins,
        }
    )

    assert result.returncode != 0
    assert "CORS_ORIGINS" in result.stderr