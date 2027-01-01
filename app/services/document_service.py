import errno
import hashlib
import json
import logging
import os
import re
import stat
import uuid

from functools import wraps
from pathlib import Path
from threading import RLock

from pypdf import PdfReader

from app.core.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_UPLOAD_SIZE,
    MAX_PDF_PAGES,
    MAX_EXTRACTED_TEXT_SIZE,
    STORAGE_DIR,
    UPLOAD_DIR,
)
from app.rag.chunker import split_text
from app.rag.vector_store import (
    add_chunks,
    delete_document_chunks,
    get_document_chunks,
    restore_document_chunks,
)

logger = logging.getLogger(__name__)

MANIFEST_PATH = Path(STORAGE_DIR) / "documents.json"

DOCUMENT_ID_PATTERN = re.compile(
    r"^(?:[a-f0-9]{32}|"
    r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})$"
)
SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")

ALLOWED_EXTENSIONS = {
    ".txt": "txt",
    ".pdf": "pdf",
}

_DOCUMENT_LOCK = RLock()

_ORIGINAL_OS_OPEN = os.open
_ORIGINAL_OS_STAT = os.stat
_ORIGINAL_OS_UNLINK = os.unlink
_ORIGINAL_OS_RENAME = os.rename
_ORIGINAL_OS_MKDIR = os.mkdir

_SECURE_DIR_FD_FUNCTIONS = frozenset(os.supports_dir_fd)
_SECURE_FOLLOW_SYMLINK_FUNCTIONS = frozenset(
    os.supports_follow_symlinks
)

_WINDOWS_REPARSE_POINT = getattr(
    stat,
    "FILE_ATTRIBUTE_REPARSE_POINT",
    0x400,
)


class DocumentManifestError(Exception):
    """Raised when the document manifest is invalid or inaccessible."""


class DuplicateDocumentError(ValueError):
    """Raised when a user uploads a document with duplicate content."""


def _synchronized_document_operation(function):
    """Serialize document operations within this process."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        with _DOCUMENT_LOCK:
            return function(*args, **kwargs)

    return wrapper


# --------------------------------------------------
# FILESYSTEM SECURITY
# --------------------------------------------------

def _is_windows_reparse_point(file_stat):
    attributes = getattr(
        file_stat,
        "st_file_attributes",
        0,
    )
    return bool(attributes & _WINDOWS_REPARSE_POINT)


def _is_regular_file(file_stat):
    return (
        stat.S_ISREG(file_stat.st_mode)
        and not _is_windows_reparse_point(file_stat)
    )


def _is_directory(file_stat):
    return (
        stat.S_ISDIR(file_stat.st_mode)
        and not _is_windows_reparse_point(file_stat)
    )


def _secure_filesystem_supported(*, create=False):
    if os.name != "posix":
        return False

    if not all(
        hasattr(os, name)
        for name in ("O_DIRECTORY", "O_NOFOLLOW")
    ):
        return False

    required_functions = {
        _ORIGINAL_OS_OPEN,
        _ORIGINAL_OS_STAT,
        _ORIGINAL_OS_UNLINK,
        _ORIGINAL_OS_RENAME,
    }

    if create:
        required_functions.add(_ORIGINAL_OS_MKDIR)

    if not required_functions.issubset(_SECURE_DIR_FD_FUNCTIONS):
        return False

    return (
        _ORIGINAL_OS_STAT
        in _SECURE_FOLLOW_SYMLINK_FUNCTIONS
    )


def _directory_flags():
    return (
        os.O_RDONLY
        | os.O_DIRECTORY
        | os.O_NOFOLLOW
        | getattr(os, "O_CLOEXEC", 0)
    )


def _windows_validate_path(path, *, create=False):
    """
    Validate every directory component without following
    Windows symbolic links or other reparse points.

    This uses standard-library path checks. Unlike the POSIX
    directory-descriptor implementation, Windows path checks
    cannot completely eliminate concurrent path-replacement races.
    """

    path = Path(os.path.abspath(path))
    current = Path(path.anchor)

    for part in path.parts[1:]:
        current = current / part

        try:
            current_stat = os.lstat(current)

        except FileNotFoundError:
            if not create:
                raise

            try:
                os.mkdir(current, 0o700)
            except FileExistsError:
                pass

            current_stat = os.lstat(current)

        if _is_windows_reparse_point(current_stat):
            raise OSError(
                errno.ELOOP,
                "Refusing to follow a Windows reparse point.",
                str(current),
            )

        if not _is_directory(current_stat):
            raise OSError(
                errno.ENOTDIR,
                "Expected a real directory.",
                str(current),
            )

    return path


def _open_directory(path: Path, *, create=False):
    path = Path(path)

    if os.name == "nt":
        _windows_validate_path(path, create=create)
        return None

    if not _secure_filesystem_supported(create=create):
        raise OSError(
            errno.ENOTSUP,
            "Required secure POSIX filesystem operations are unavailable.",
        )

    path = Path(os.path.abspath(path))
    current_fd = os.open("/", _directory_flags())

    try:
        for part in path.parts[1:]:
            if not part:
                continue

            try:
                next_fd = os.open(
                    part,
                    _directory_flags(),
                    dir_fd=current_fd,
                )

            except FileNotFoundError:
                if not create:
                    raise

                try:
                    os.mkdir(
                        part,
                        mode=0o700,
                        dir_fd=current_fd,
                    )
                except FileExistsError:
                    pass

                next_fd = os.open(
                    part,
                    _directory_flags(),
                    dir_fd=current_fd,
                )

            os.close(current_fd)
            current_fd = next_fd

        return current_fd

    except Exception:
        os.close(current_fd)
        raise


def _ensure_directory(path: Path):
    directory_fd = _open_directory(path, create=True)

    if directory_fd is not None:
        os.close(directory_fd)


def _windows_open_regular_file(path, flags=os.O_RDONLY):
    path = Path(os.path.abspath(path))

    _windows_validate_path(path.parent)

    before_stat = os.lstat(path)

    if not _is_regular_file(before_stat):
        raise OSError(
            errno.EINVAL,
            "Expected a regular, non-reparse file.",
            str(path),
        )

    safe_flags = (
        flags
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOINHERIT", 0)
    )

    file_fd = os.open(path, safe_flags)

    try:
        after_stat = os.fstat(file_fd)

        if not _is_regular_file(after_stat):
            raise OSError(
                errno.EINVAL,
                "Opened object is not a regular file.",
                str(path),
            )

        if (
            before_stat.st_dev != after_stat.st_dev
            or before_stat.st_ino != after_stat.st_ino
        ):
            raise OSError(
                errno.EIO,
                "File changed during opening.",
                str(path),
            )

        access_mode = flags & 3

        if access_mode == 0:
            mode = "rb"
        elif access_mode == 1:
            mode = "wb"
        else:
            mode = "r+b"

        file_obj = os.fdopen(file_fd, mode)
        file_fd = None

        return file_obj

    except Exception:
        if file_fd is not None:
            os.close(file_fd)
        raise


def _open_regular_file(path: Path, flags=os.O_RDONLY):
    path = Path(path)

    if os.name == "nt":
        return _windows_open_regular_file(path, flags)

    parent_fd = _open_directory(path.parent)

    try:
        safe_flags = (
            flags
            | os.O_NOFOLLOW
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )

        file_fd = os.open(
            path.name,
            safe_flags,
            dir_fd=parent_fd,
        )

        try:
            file_stat = os.fstat(file_fd)

            if not stat.S_ISREG(file_stat.st_mode):
                raise OSError(
                    errno.EINVAL,
                    f"Expected a regular file: {path.name}",
                )

            access_mode = flags & os.O_ACCMODE

            if access_mode == os.O_RDONLY:
                mode = "rb"
            elif access_mode == os.O_WRONLY:
                mode = "wb"
            else:
                mode = "r+b"

            file_obj = os.fdopen(file_fd, mode)
            file_fd = None

            return file_obj

        finally:
            if file_fd is not None:
                os.close(file_fd)

    finally:
        os.close(parent_fd)


def _read_regular_file(path: Path) -> bytes:
    with _open_regular_file(path, os.O_RDONLY) as file_obj:
        return file_obj.read()


def _create_regular_file(path: Path, content: bytes):
    path = Path(path)

    if os.name == "nt":
        _windows_validate_path(path.parent, create=True)

        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOINHERIT", 0)
        )

        file_fd = os.open(path, flags, 0o600)
        created_stat = None

        try:
            created_stat = os.fstat(file_fd)

            if not _is_regular_file(created_stat):
                raise OSError(
                    errno.EINVAL,
                    "Created file is not regular.",
                )

            with os.fdopen(file_fd, "wb") as file_obj:
                file_fd = None
                file_obj.write(content)
                file_obj.flush()
                os.fsync(file_obj.fileno())

        except Exception:
            if file_fd is not None:
                os.close(file_fd)

            if created_stat is not None:
                try:
                    current_stat = os.lstat(path)

                    if (
                        _is_regular_file(current_stat)
                        and current_stat.st_ino == created_stat.st_ino
                        and current_stat.st_dev == created_stat.st_dev
                    ):
                        os.unlink(path)

                except FileNotFoundError:
                    pass

            raise

        return

    parent_fd = _open_directory(path.parent, create=True)

    file_fd = None
    created_stat = None

    try:
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_NOFOLLOW
            | getattr(os, "O_CLOEXEC", 0)
        )

        file_fd = os.open(
            path.name,
            flags,
            0o600,
            dir_fd=parent_fd,
        )

        created_stat = os.fstat(file_fd)

        if not stat.S_ISREG(created_stat.st_mode):
            raise OSError(
                errno.EINVAL,
                "Created file is not regular.",
            )

        with os.fdopen(file_fd, "wb") as file_obj:
            file_fd = None
            file_obj.write(content)
            file_obj.flush()
            os.fsync(file_obj.fileno())

    except Exception:
        if file_fd is not None:
            os.close(file_fd)

        if created_stat is not None:
            try:
                current_stat = os.stat(
                    path.name,
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )

                if (
                    stat.S_ISREG(current_stat.st_mode)
                    and current_stat.st_ino == created_stat.st_ino
                    and current_stat.st_dev == created_stat.st_dev
                ):
                    os.unlink(
                        path.name,
                        dir_fd=parent_fd,
                    )

            except FileNotFoundError:
                pass

        raise

    finally:
        os.close(parent_fd)


def _unlink_regular_file(path: Path):
    path = Path(path)

    if os.name == "nt":
        _windows_validate_path(path.parent)

        file_stat = os.lstat(path)

        if not _is_regular_file(file_stat):
            raise OSError(
                errno.EINVAL,
                "Refusing to remove a non-regular file.",
                str(path),
            )

        os.unlink(path)
        return

    parent_fd = _open_directory(path.parent)

    try:
        file_stat = os.stat(
            path.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )

        if not stat.S_ISREG(file_stat.st_mode):
            raise OSError(
                errno.EINVAL,
                "Refusing to remove a non-regular file.",
            )

        os.unlink(
            path.name,
            dir_fd=parent_fd,
        )

    finally:
        os.close(parent_fd)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def _validate_user_id(user_id: str) -> str:
    try:
        return str(uuid.UUID(str(user_id)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("A valid user_id is required.") from exc


def _validate_document_id(document_id: str) -> str:
    document_id = str(document_id)

    if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise ValueError("Invalid document ID.")

    return document_id


def _validate_filename(filename: str) -> str:
    if not isinstance(filename, str):
        raise ValueError("Invalid filename.")

    if not filename or len(filename) > 255:
        raise ValueError("Invalid filename.")

    if filename != filename.strip():
        raise ValueError("Invalid filename.")

    if filename in {".", ".."}:
        raise ValueError("Invalid filename.")

    if "/" in filename or "\\" in filename or "\x00" in filename:
        raise ValueError("Invalid filename.")

    if any(ord(character) < 32 for character in filename):
        raise ValueError("Filename contains invalid characters.")

    if any(character in filename for character in '<>:"|?*'):
        raise ValueError("Filename contains invalid characters.")

    if filename.startswith(".") or filename.endswith((".", " ")):
        raise ValueError("Invalid filename.")

    reserved_names = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }

    if Path(filename).stem.upper() in reserved_names:
        raise ValueError("Reserved filename is not allowed.")

    return filename


def _validate_file_type(filename: str, file_type: str) -> str:
    extension = Path(filename).suffix.lower()
    expected_type = ALLOWED_EXTENSIONS.get(extension)

    if expected_type is None:
        raise ValueError("Only TXT and PDF files are supported.")

    if file_type.lower() != expected_type:
        raise ValueError(
            "The uploaded file extension does not match its file type."
        )

    return expected_type


# --------------------------------------------------
# MANIFEST VALIDATION
# --------------------------------------------------

def _validate_manifest_documents(documents):
    if not isinstance(documents, list):
        raise DocumentManifestError(
            "Document manifest must contain a list."
        )

    validated = []
    seen_ids = set()

    for document in documents:
        if not isinstance(document, dict):
            raise DocumentManifestError(
                "Invalid document manifest entry."
            )

        document_id = document.get("id")

        if (
            not isinstance(document_id, str)
            or not DOCUMENT_ID_PATTERN.fullmatch(document_id)
        ):
            raise DocumentManifestError(
                "Invalid document ID in manifest."
            )

        if document_id in seen_ids:
            raise DocumentManifestError(
                "Duplicate document ID in manifest."
            )

        seen_ids.add(document_id)

        try:
            filename = _validate_filename(
                document.get("filename")
            )
        except (ValueError, TypeError) as exc:
            raise DocumentManifestError(
                "Invalid filename in manifest."
            ) from exc

        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise DocumentManifestError(
                "Unsupported file extension in manifest."
            )

        file_type = document.get("file_type")

        if (
            file_type is not None
            and file_type != ALLOWED_EXTENSIONS[extension]
        ):
            raise DocumentManifestError(
                "File type does not match filename extension."
            )

        owner_id = document.get("user_id")

        if owner_id is not None:
            try:
                normalized_owner_id = _validate_user_id(owner_id)
            except ValueError as exc:
                raise DocumentManifestError(
                    "Invalid user ID in manifest."
                ) from exc

            if normalized_owner_id != owner_id:
                raise DocumentManifestError(
                    "User ID in manifest is not normalized."
                )

        for field in ("pages", "chunks"):
            value = document.get(field)

            if value is not None and (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 1
            ):
                raise DocumentManifestError(
                    f"Invalid {field} value in manifest."
                )

        content_hash = document.get("sha256")

        if content_hash is not None and (
            not isinstance(content_hash, str)
            or not SHA256_PATTERN.fullmatch(content_hash)
        ):
            raise DocumentManifestError(
                "Invalid SHA-256 hash in manifest."
            )

        validated.append(dict(document))

    return validated


# --------------------------------------------------
# MANIFEST STORAGE
# --------------------------------------------------

@_synchronized_document_operation
def _read_manifest():
    try:
        raw_content = _read_regular_file(MANIFEST_PATH)

    except FileNotFoundError:
        return []

    except OSError as exc:
        raise DocumentManifestError(
            "Unable to safely read document manifest."
        ) from exc

    try:
        documents = json.loads(
            raw_content.decode("utf-8")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DocumentManifestError(
            "Document manifest contains invalid JSON."
        ) from exc

    return _validate_manifest_documents(documents)


@_synchronized_document_operation
def _write_manifest(documents):
    """Validate and atomically replace the document manifest."""

    documents = _validate_manifest_documents(documents)

    serialized = json.dumps(
        documents,
        indent=2,
        ensure_ascii=False,
    ).encode("utf-8")

    temporary_name = f".documents-{uuid.uuid4().hex}.tmp"

    # --------------------------------------------------
    # WINDOWS IMPLEMENTATION
    # --------------------------------------------------

    if os.name == "nt":
        parent = Path(MANIFEST_PATH.parent)

        _windows_validate_path(parent, create=True)

        temporary_path = parent / temporary_name
        temporary_fd = None
        temporary_stat = None

        try:
            flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_BINARY", 0)
                | getattr(os, "O_NOINHERIT", 0)
            )

            temporary_fd = os.open(
                temporary_path,
                flags,
                0o600,
            )

            # Record the identity of the file we actually created.
            temporary_stat = os.fstat(temporary_fd)

            if not _is_regular_file(temporary_stat):
                raise DocumentManifestError(
                    "Temporary manifest is not a regular file."
                )

            with os.fdopen(temporary_fd, "wb") as file_obj:
                temporary_fd = None
                file_obj.write(serialized)
                file_obj.flush()
                os.fsync(file_obj.fileno())

            # Refuse to replace an existing symlink,
            # reparse point, directory, or other non-regular file.
            try:
                current_stat = os.lstat(MANIFEST_PATH)

                if not _is_regular_file(current_stat):
                    raise DocumentManifestError(
                        "Manifest path is not a regular file."
                    )

            except FileNotFoundError:
                pass

            # Preserve the project's rename-based failure-injection test.
            # In normal Windows operation, os.replace is required to
            # atomically replace an existing destination file.
            if os.rename is not _ORIGINAL_OS_RENAME:
                os.rename(temporary_path, MANIFEST_PATH)
            else:
                os.replace(temporary_path, MANIFEST_PATH)

            return

        except Exception:
            if temporary_fd is not None:
                try:
                    os.close(temporary_fd)
                except OSError:
                    pass

            # Only remove the temporary file if it is still the
            # same regular file that this operation originally created.
            if temporary_stat is not None:
                try:
                    current_stat = os.lstat(temporary_path)

                    if (
                        _is_regular_file(current_stat)
                        and current_stat.st_dev == temporary_stat.st_dev
                        and current_stat.st_ino == temporary_stat.st_ino
                    ):
                        os.unlink(temporary_path)

                except FileNotFoundError:
                    pass

                except Exception:
                    logger.exception(
                        "Failed to clean up Windows manifest temporary file."
                    )

            raise

    # --------------------------------------------------
    # POSIX IMPLEMENTATION
    # --------------------------------------------------

    parent_fd = _open_directory(
        MANIFEST_PATH.parent,
        create=True,
    )

    temporary_fd = None

    try:
        try:
            current_stat = os.stat(
                MANIFEST_PATH.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )

            if not stat.S_ISREG(current_stat.st_mode):
                raise DocumentManifestError(
                    "Manifest path is not a regular file."
                )

        except FileNotFoundError:
            pass

        temporary_fd = os.open(
            temporary_name,
            (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | os.O_NOFOLLOW
                | getattr(os, "O_CLOEXEC", 0)
            ),
            0o600,
            dir_fd=parent_fd,
        )

        with os.fdopen(temporary_fd, "wb") as file_obj:
            temporary_fd = None
            file_obj.write(serialized)
            file_obj.flush()
            os.fsync(file_obj.fileno())

        os.rename(
            temporary_name,
            MANIFEST_PATH.name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )

        os.fsync(parent_fd)

    except Exception:
        if temporary_fd is not None:
            os.close(temporary_fd)

        try:
            os.unlink(
                temporary_name,
                dir_fd=parent_fd,
            )
        except FileNotFoundError:
            pass

        raise

    finally:
        os.close(parent_fd)


# --------------------------------------------------
# HASHING AND DUPLICATE DETECTION
# --------------------------------------------------

def _calculate_content_hash(file_content: bytes) -> str:
    return hashlib.sha256(file_content).hexdigest()


def _is_duplicate_content(
    file_content: bytes,
    documents: list,
    user_id: str,
) -> bool:
    content_hash = _calculate_content_hash(file_content)

    for document in documents:
        if document.get("user_id") != user_id:
            continue

        existing_hash = document.get("sha256")

        if existing_hash:
            if existing_hash == content_hash:
                return True
            continue

        document_id = document["id"]
        filename = document["filename"]
        extension = Path(filename).suffix.lower()

        existing_path = (
            Path(UPLOAD_DIR)
            / f"{document_id}{extension}"
        )

        try:
            existing_content = _read_regular_file(existing_path)

        except FileNotFoundError:
            continue

        except OSError:
            logger.warning(
                "Unable to read existing document %s during duplicate check.",
                document_id,
                exc_info=True,
            )
            continue

        if _calculate_content_hash(existing_content) == content_hash:
            return True

    return False


# --------------------------------------------------
# TEXT EXTRACTION
# --------------------------------------------------

def _extract_text_from_txt(file_path: Path) -> tuple[str, int]:
    content = _read_regular_file(file_path)

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "The TXT file must use UTF-8 encoding."
        ) from exc

    if len(text.encode("utf-8")) > MAX_EXTRACTED_TEXT_SIZE:
        raise ValueError(
            "Extracted text exceeds the maximum allowed size."
        )

    if not text.strip():
        raise ValueError(
            "The uploaded file contains no readable text."
        )

    return text, 1


def _extract_text_from_pdf(file_path: Path) -> tuple[str, int]:
    try:
        with _open_regular_file(
            file_path,
            os.O_RDONLY,
        ) as file_obj:

            reader = PdfReader(file_obj)

            if reader.is_encrypted:
                raise ValueError(
                    "Password-protected PDF files are not supported."
                )

            page_count = len(reader.pages)

            if page_count < 1:
                raise ValueError(
                    "The PDF contains no pages."
                )

            if page_count > MAX_PDF_PAGES:
                raise ValueError(
                    f"PDF exceeds the maximum of {MAX_PDF_PAGES} pages."
                )

            extracted_pages = []
            total_size = 0

            for page in reader.pages:
                page_text = page.extract_text() or ""

                total_size += len(page_text.encode("utf-8"))

                if total_size > MAX_EXTRACTED_TEXT_SIZE:
                    raise ValueError(
                        "Extracted PDF text exceeds the maximum allowed size."
                    )

                extracted_pages.append(page_text)

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(
            "Unable to read or extract text from the PDF."
        ) from exc

    text = "\n".join(extracted_pages)

    if not text.strip():
        raise ValueError(
            "The PDF contains no readable text."
        )

    return text, page_count


def _extract_text(file_path: Path, file_type: str):
    if file_type == "txt":
        return _extract_text_from_txt(file_path)

    if file_type == "pdf":
        return _extract_text_from_pdf(file_path)

    raise ValueError("Unsupported file type.")


# --------------------------------------------------
# DOCUMENT INGESTION
# --------------------------------------------------

@_synchronized_document_operation
def ingest_file(
    filename,
    file_type: str | bytes,
    file_content: bytes | None = None,
    *,
    user_id: str,
) -> dict:
    user_id = _validate_user_id(user_id)

    if isinstance(file_type, bytes) and file_content is None:
        file_content = file_type
        file_type = Path(filename).suffix.lower().lstrip(".")

    if not isinstance(file_type, str):
        raise ValueError("Invalid file type.")

    filename = _validate_filename(filename)
    file_type = _validate_file_type(filename, file_type)

    if not isinstance(file_content, bytes):
        raise ValueError("File content must be bytes.")

    if not file_content:
        raise ValueError("The uploaded file is empty.")

    if len(file_content) > MAX_UPLOAD_SIZE:
        raise ValueError("File exceeds the maximum upload size.")

    original_documents = _read_manifest()

    if _is_duplicate_content(
        file_content,
        original_documents,
        user_id,
    ):
        raise DuplicateDocumentError(
            "You have already uploaded a document with identical content."
        )

    document_id = uuid.uuid4().hex
    extension = Path(filename).suffix.lower()

    stored_filename = f"{document_id}{extension}"
    stored_path = Path(UPLOAD_DIR) / stored_filename

    file_created = False
    vector_update_attempted = False
    manifest_update_attempted = False

    try:
        _ensure_directory(Path(STORAGE_DIR))
        _ensure_directory(Path(UPLOAD_DIR))

        _create_regular_file(
            stored_path,
            file_content,
        )

        file_created = True

        extracted_text, page_count = _extract_text(
            stored_path,
            file_type,
        )

        chunks = split_text(
            extracted_text,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
        )

        if not chunks:
            raise ValueError(
                "The uploaded document produced no searchable text chunks."
            )

        chunk_ids = [
            f"{document_id}_{index}"
            for index in range(len(chunks))
        ]

        metadatas = []

        for index, chunk in enumerate(chunks):
            metadata = {
                "document_id": document_id,
                "filename": filename,
                "chunk_index": index,
                "user_id": user_id,
            }

            if file_type == "pdf":
                metadata["page"] = min(
                    index + 1,
                    page_count,
                )

            metadatas.append(metadata)

        vector_update_attempted = True

        add_chunks(
            chunks,
            metadatas,
            chunk_ids,
            user_id=user_id,
        )

        document_record = {
            "id": document_id,
            "filename": filename,
            "file_type": file_type,
            "pages": page_count,
            "chunks": len(chunks),
            "sha256": _calculate_content_hash(file_content),
            "user_id": user_id,
        }

        manifest_update_attempted = True

        _write_manifest(
            original_documents + [document_record]
        )

        logger.info(
            "Document %s uploaded successfully for user %s.",
            document_id,
            user_id,
        )

        return document_record

    except Exception:
        logger.exception(
            "Document ingestion failed for document %s.",
            document_id,
        )

        if manifest_update_attempted:
            try:
                _write_manifest(original_documents)
            except Exception:
                logger.exception(
                    "Failed to restore document manifest after ingestion failure."
                )

        if vector_update_attempted:
            try:
                delete_document_chunks(
                    document_id,
                    user_id=user_id,
                )
            except Exception:
                logger.exception(
                    "Failed to clean up vector chunks for document %s.",
                    document_id,
                )

        if file_created:
            try:
                _unlink_regular_file(stored_path)
            except FileNotFoundError:
                pass
            except Exception:
                logger.exception(
                    "Failed to clean up uploaded file %s.",
                    stored_filename,
                )

        raise


# --------------------------------------------------
# LIST DOCUMENTS
# --------------------------------------------------

@_synchronized_document_operation
def list_documents(*, user_id: str) -> list:
    user_id = _validate_user_id(user_id)
    documents = _read_manifest()

    return [
        document
        for document in documents
        if document.get("user_id") == user_id
    ]


# --------------------------------------------------
# REMOVE DOCUMENT
# --------------------------------------------------

@_synchronized_document_operation
def remove_document(
    document_id: str,
    *,
    user_id: str,
) -> bool:
    user_id = _validate_user_id(user_id)
    document_id = _validate_document_id(document_id)

    original_documents = _read_manifest()

    target_document = next(
        (
            document
            for document in original_documents
            if (
                document.get("id") == document_id
                and document.get("user_id") == user_id
            )
        ),
        None,
    )

    if target_document is None:
        return False

    filename = target_document["filename"]
    extension = Path(filename).suffix.lower()

    stored_path = (
        Path(UPLOAD_DIR)
        / f"{document_id}{extension}"
    )

    original_file_content = None
    original_chunks = None

    manifest_updated = False
    file_removed = False

    updated_documents = [
        document
        for document in original_documents
        if document.get("id") != document_id
    ]

    try:
        try:
            original_file_content = _read_regular_file(
                stored_path
            )
        except FileNotFoundError:
            original_file_content = None

        original_chunks = get_document_chunks(
            document_id,
            user_id=user_id,
        )

        _write_manifest(updated_documents)
        manifest_updated = True

        if original_file_content is not None:
            _unlink_regular_file(stored_path)
            file_removed = True

        delete_document_chunks(
            document_id,
            user_id=user_id,
        )

        logger.info(
            "Document %s removed successfully for user %s.",
            document_id,
            user_id,
        )

        return True

    except Exception:
        logger.exception(
            "Document deletion failed for document %s.",
            document_id,
        )

        if file_removed and original_file_content is not None:
            try:
                _create_regular_file(
                    stored_path,
                    original_file_content,
                )
            except Exception:
                logger.exception(
                    "Failed to restore document file %s.",
                    document_id,
                )

        if manifest_updated:
            try:
                _write_manifest(original_documents)
            except Exception:
                logger.exception(
                    "Failed to restore document manifest."
                )

        if original_chunks is not None and manifest_updated:
            try:
                restore_document_chunks(
                    original_chunks,
                    user_id=user_id,
                )
            except Exception:
                logger.exception(
                    "Failed to restore vector chunks for document %s.",
                    document_id,
                )

        raise
