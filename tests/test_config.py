
import os
import subprocess
import sys

import pytest


# --------------------------------------------------
# CONFIGURATION TEST HELPER
# --------------------------------------------------

def run_config_import(env_overrides=None):
    env = os.environ.copy()

    env.update(
        {
            "JWT_SECRET_KEY": (
                "test-secret-key-for-config-validation-123456"
            ),
        }
    )

    if env_overrides:
        env.update(env_overrides)

    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import app.core.config",
        ],
        env=env,
        capture_output=True,
        text=True,
    )


# --------------------------------------------------
# INTEGER CONFIGURATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "value",
    ["0", "-1", "invalid", "1.5"],
)
def test_invalid_positive_integer_is_rejected(value):
    result = run_config_import(
        {"CHUNK_SIZE": value}
    )

    assert result.returncode != 0
    assert "CHUNK_SIZE" in result.stderr


@pytest.mark.parametrize(
    "value",
    ["1", "100", "800", "1000"],
)
def test_valid_positive_integer_is_accepted(value):
    result = run_config_import(
        {
            "CHUNK_SIZE": value,
            "CHUNK_OVERLAP": "0",
        }
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "value",
    ["-1", "invalid", "1.5"],
)
def test_invalid_non_negative_integer_is_rejected(value):
    result = run_config_import(
        {"CHUNK_OVERLAP": value}
    )

    assert result.returncode != 0
    assert "CHUNK_OVERLAP" in result.stderr


def test_zero_non_negative_integer_is_accepted():
    result = run_config_import(
        {"CHUNK_OVERLAP": "0"}
    )

    assert result.returncode == 0, result.stderr


# --------------------------------------------------
# CHUNK CONFIGURATION
# --------------------------------------------------

def test_chunk_overlap_must_be_smaller_than_chunk_size():
    result = run_config_import(
        {
            "CHUNK_SIZE": "100",
            "CHUNK_OVERLAP": "100",
        }
    )

    assert result.returncode != 0
    assert "CHUNK_OVERLAP" in result.stderr


def test_valid_chunk_configuration_is_accepted():
    result = run_config_import(
        {
            "CHUNK_SIZE": "800",
            "CHUNK_OVERLAP": "150",
        }
    )

    assert result.returncode == 0, result.stderr


# --------------------------------------------------
# FLOAT CONFIGURATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "value",
    [
        "nan",
        "inf",
        "-inf",
        "invalid",
    ],
)
def test_non_finite_float_is_rejected(value):
    result = run_config_import(
        {
            "MAX_RETRIEVAL_DISTANCE": value,
        }
    )

    assert result.returncode != 0


@pytest.mark.parametrize(
    "value",
    [
        "-0.1",
        "2.1",
    ],
)
def test_retrieval_distance_outside_range_is_rejected(value):
    result = run_config_import(
        {
            "MAX_RETRIEVAL_DISTANCE": value,
        }
    )

    assert result.returncode != 0
    assert "MAX_RETRIEVAL_DISTANCE" in result.stderr


@pytest.mark.parametrize(
    "value",
    [
        "0",
        "0.75",
        "1",
        "2",
    ],
)
def test_valid_retrieval_distance_is_accepted(value):
    result = run_config_import(
        {
            "MAX_RETRIEVAL_DISTANCE": value,
        }
    )

    assert result.returncode == 0, result.stderr


# --------------------------------------------------
# JWT CONFIGURATION
# --------------------------------------------------

def test_missing_jwt_secret_is_rejected():
    result = run_config_import(
        {
            "JWT_SECRET_KEY": "",
        }
    )

    assert result.returncode != 0
    assert "JWT_SECRET_KEY" in result.stderr


def test_short_jwt_secret_is_rejected():
    result = run_config_import(
        {
            "JWT_SECRET_KEY": "short-secret",
        }
    )

    assert result.returncode != 0
    assert "JWT_SECRET_KEY" in result.stderr


def test_valid_jwt_configuration_is_accepted():
    result = run_config_import()

    assert result.returncode == 0, result.stderr


def test_unsupported_jwt_algorithm_is_rejected():
    result = run_config_import(
        {
            "JWT_ALGORITHM": "HS512",
        }
    )

    assert result.returncode != 0
    assert "JWT_ALGORITHM" in result.stderr


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "origins",
    [
        "*",
        "",
        "https://example.com/path",
        "https://example.com?query=1",
        "https://example.com#fragment",
        "https://user:password@example.com",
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


@pytest.mark.parametrize(
    "origins",
    [
        "https://example.com",
        "http://localhost:5173",
        "https://example.com,https://api.example.com",
    ],
)
def test_valid_cors_origins_are_accepted(origins):
    result = run_config_import(
        {
            "CORS_ORIGINS": origins,
        }
    )

    assert result.returncode == 0, result.stderr


# --------------------------------------------------
# STORAGE DIRECTORY SECURITY
# --------------------------------------------------

@pytest.mark.parametrize(
    "relationship",
    [
        "same_directory",
        "chroma_inside_storage",
        "storage_inside_chroma",
        "upload_equals_storage",
        "upload_outside_storage",
    ],
)
def test_unsafe_storage_directory_relationships_are_rejected(
    tmp_path,
    relationship,
):
    chroma_dir = tmp_path / "chroma"
    storage_dir = tmp_path / "storage"
    upload_dir = storage_dir / "uploads"

    if relationship == "same_directory":
        chroma_dir = storage_dir

    elif relationship == "chroma_inside_storage":
        chroma_dir = storage_dir / "chroma"

    elif relationship == "storage_inside_chroma":
        storage_dir = chroma_dir / "storage"
        upload_dir = storage_dir / "uploads"

    elif relationship == "upload_equals_storage":
        upload_dir = storage_dir

    elif relationship == "upload_outside_storage":
        upload_dir = tmp_path / "uploads"

    result = run_config_import(
        {
            "CHROMA_DIR": str(chroma_dir),
            "STORAGE_DIR": str(storage_dir),
            "UPLOAD_DIR": str(upload_dir),
        }
    )

    assert result.returncode != 0
    assert (
        "CHROMA_DIR" in result.stderr
        or "UPLOAD_DIR" in result.stderr
    )


def test_valid_separate_storage_directories_are_accepted(tmp_path):
    chroma_dir = tmp_path / "chroma"
    storage_dir = tmp_path / "storage"
    upload_dir = storage_dir / "uploads"

    result = run_config_import(
        {
            "CHROMA_DIR": str(chroma_dir),
            "STORAGE_DIR": str(storage_dir),
            "UPLOAD_DIR": str(upload_dir),
        }
    )

    assert result.returncode == 0, result.stderr


def test_storage_symlink_overlap_is_rejected(tmp_path):
    chroma_dir = tmp_path / "chroma"
    storage_target = tmp_path / "storage-target"
    storage_link = tmp_path / "storage-link"

    chroma_dir.mkdir()
    storage_target.mkdir()

    try:
        storage_link.symlink_to(
            chroma_dir,
            target_is_directory=True,
        )
    except OSError as exc:
        pytest.skip(
            f"Directory symlinks are unavailable: {exc}"
        )

    result = run_config_import(
        {
            "CHROMA_DIR": str(chroma_dir),
            "STORAGE_DIR": str(storage_link),
            "UPLOAD_DIR": str(storage_link / "uploads"),
        }
    )

    assert result.returncode != 0
    assert "CHROMA_DIR" in result.stderr


@pytest.mark.parametrize(
    "target_name",
    [
        "outside",
        "chroma",
    ],
)
def test_upload_symlink_escape_is_rejected(
    tmp_path,
    target_name,
):
    chroma_dir = tmp_path / "chroma"
    storage_dir = tmp_path / "storage"

    chroma_dir.mkdir()
    storage_dir.mkdir()

    if target_name == "outside":
        upload_target = tmp_path / "outside"
    else:
        upload_target = chroma_dir

    upload_target.mkdir(exist_ok=True)

    upload_link = storage_dir / "uploads"

    try:
        upload_link.symlink_to(
            upload_target,
            target_is_directory=True,
        )
    except OSError as exc:
        pytest.skip(
            f"Directory symlinks are unavailable: {exc}"
        )

    result = run_config_import(
        {
            "CHROMA_DIR": str(chroma_dir),
            "STORAGE_DIR": str(storage_dir),
            "UPLOAD_DIR": str(upload_link),
        }
    )

    assert result.returncode != 0
    assert "UPLOAD_DIR" in result.stderr


def test_default_storage_configuration_is_accepted():
    env = os.environ.copy()

    env.pop("CHROMA_DIR", None)
    env.pop("STORAGE_DIR", None)
    env.pop("UPLOAD_DIR", None)

    env["JWT_SECRET_KEY"] = (
        "test-secret-key-for-config-validation-123456"
    )

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import app.core.config",
        ],
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
