"""Attachment storage: directory convention, upload validation and capacity checks.

Two roots live under the backend data directory (``application_settings.local_data_path``):
``media`` for agent-produced files and ``uploads`` for user uploads. Both follow the
same layout ``<root>/<storage_id>/<thread_id>/``. The desktop copies user uploads into
the uploads root itself; this module treats such paths as untrusted input: it
canonicalizes them, asserts the uploads-root prefix, rejects symlinks, enforces size
and mime caps, and renames the file to a backend-minted uuid name. The original
filename survives only as attachment metadata.
"""

import mimetypes
import os
import re
import uuid
from pathlib import Path
from typing import Literal

from chibi.config import application_settings
from chibi.exceptions import AttachmentValidationError
from chibi.models import AttachmentKind, AttachmentMeta

AttachmentDirKind = Literal["media", "uploads"]

MEDIA_DIR_NAME: AttachmentDirKind = "media"
UPLOADS_DIR_NAME: AttachmentDirKind = "uploads"

MAX_ATTACHMENTS_PER_MESSAGE = 20
MAX_IMAGE_ATTACHMENT_BYTES = 20 * 1024 * 1024
MAX_AUDIO_ATTACHMENT_BYTES = 25 * 1024 * 1024
MAX_VIDEO_ATTACHMENT_BYTES = 200 * 1024 * 1024
MAX_FILE_ATTACHMENT_BYTES = 50 * 1024 * 1024
MAX_ATTACHMENT_BYTES: dict[AttachmentKind, int] = {
    "image": MAX_IMAGE_ATTACHMENT_BYTES,
    "audio": MAX_AUDIO_ATTACHMENT_BYTES,
    "video": MAX_VIDEO_ATTACHMENT_BYTES,
    "file": MAX_FILE_ATTACHMENT_BYTES,
}
MAX_FILENAME_LENGTH = 255
MAX_SUFFIX_LENGTH = 16

IMAGE_MIME_TYPES = frozenset(
    {
        "image/avif",
        "image/bmp",
        "image/gif",
        "image/jpeg",
        "image/png",
        "image/tiff",
        "image/webp",
    }
)
AUDIO_MIME_TYPES = frozenset(
    {
        "audio/aac",
        "audio/flac",
        "audio/mp4",
        "audio/mpeg",
        "audio/ogg",
        "audio/wav",
        "audio/webm",
        "audio/x-m4a",
        "audio/x-wav",
    }
)
VIDEO_MIME_TYPES = frozenset(
    {
        "video/mp4",
        "video/ogg",
        "video/quicktime",
        "video/webm",
        "video/x-matroska",
    }
)

_MIME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*$")
_SUFFIX_PATTERN = re.compile(r"[^a-z0-9.]")
UNKNOWN_MIME_TYPE = "application/octet-stream"


def attachment_root(kind: AttachmentDirKind) -> Path:
    """Return the root directory for an attachment storage kind.

    Args:
        kind: ``media`` for agent-produced files or ``uploads`` for user uploads.

    Returns:
        The root directory (not created; creation is lazy).
    """
    return Path(application_settings.local_data_path) / kind


def attachment_dir(kind: AttachmentDirKind, storage_id: str, thread_id: int) -> Path:
    """Return the storage directory for a storage id and thread.

    Args:
        kind: ``media`` for agent-produced files or ``uploads`` for user uploads.
        storage_id: Storage owner identifier (a single safe path segment).
        thread_id: Thread the attachments belong to.

    Returns:
        The thread-scoped directory path (not created; creation is lazy).

    Raises:
        AttachmentValidationError: If the storage id is not a safe path segment.
    """
    _validate_storage_id(storage_id)
    return attachment_root(kind) / storage_id / str(int(thread_id))


def ensure_attachment_dir(kind: AttachmentDirKind, storage_id: str, thread_id: int) -> Path:
    """Create (lazily) and return the storage directory for a storage id and thread.

    Args:
        kind: ``media`` for agent-produced files or ``uploads`` for user uploads.
        storage_id: Storage owner identifier (a single safe path segment).
        thread_id: Thread the attachments belong to.

    Returns:
        The existing thread-scoped directory.

    Raises:
        AttachmentValidationError: If the storage id is not a safe path segment.
    """
    directory = attachment_dir(kind, storage_id, thread_id)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def sanitize_filename(name: str) -> str:
    """Strip path separators, control characters and traversal prefixes from a filename.

    Args:
        name: Raw client-supplied filename.

    Returns:
        A safe display-only filename of at most ``MAX_FILENAME_LENGTH`` characters.
    """
    cleaned = "".join(character for character in name if character.isprintable() and character not in "/\\")
    cleaned = cleaned.strip(". ")
    if not cleaned:
        return "file"
    return cleaned[:MAX_FILENAME_LENGTH]


def normalize_mime_type(mime_type: str) -> str:
    """Lowercase a MIME type and drop any parameters.

    Args:
        mime_type: Raw MIME type, possibly with parameters (``image/png; charset=...``).

    Returns:
        The bare lowercase ``type/subtype`` string.
    """
    return mime_type.split(";", 1)[0].strip().lower()


def guess_mime_type(filename: str) -> str:
    """Guess a MIME type from a filename.

    Args:
        filename: File name to guess from.

    Returns:
        The guessed MIME type, or ``application/octet-stream`` when unknown.
    """
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or UNKNOWN_MIME_TYPE


def kind_from_mime(mime_type: str) -> AttachmentKind:
    """Derive the attachment kind from a MIME type.

    Args:
        mime_type: MIME type to classify.

    Returns:
        ``image``, ``audio`` or ``video`` for known media types, ``file`` otherwise.
    """
    mime = normalize_mime_type(mime_type)
    if mime in IMAGE_MIME_TYPES:
        return "image"
    if mime in AUDIO_MIME_TYPES:
        return "audio"
    if mime in VIDEO_MIME_TYPES:
        return "video"
    return "file"


def ensure_attachments_capacity(existing: list[AttachmentMeta] | None, adding: int = 1) -> None:
    """Check that a message can accept more attachments without exceeding the cap.

    Args:
        existing: Attachments already registered on the message.
        adding: Number of attachments about to be added.

    Raises:
        AttachmentValidationError: If the cap ``MAX_ATTACHMENTS_PER_MESSAGE`` would be exceeded.
    """
    current = len(existing) if existing else 0
    if current + adding > MAX_ATTACHMENTS_PER_MESSAGE:
        raise AttachmentValidationError(
            f"Too many attachments: at most {MAX_ATTACHMENTS_PER_MESSAGE} per message is allowed"
        )



# Fallback MIME types for agent-produced media whose filename carries no
# usable extension.
DEFAULT_MEDIA_MIME_TYPES: dict[AttachmentKind, str] = {
    "image": "image/png",
    "audio": "audio/mpeg",
    "video": "video/mp4",
    "file": UNKNOWN_MIME_TYPE,
}


def save_media_file(
    data: bytes,
    storage_id: str,
    thread_id: int,
    filename: str | None = None,
    mime_type: str | None = None,
    kind: AttachmentKind = "image",
) -> AttachmentMeta:
    """Persist agent-produced media bytes under the media root.

    The bytes are written under ``media/<storage_id>/<thread_id>/`` with a
    backend-minted uuid name; the caller-supplied filename survives only as
    sanitized metadata. Unlike :func:`validate_upload` the payload is
    backend-trusted, so the per-kind MIME allowlist is not enforced here,
    only the size cap and the directory convention apply.

    Args:
        data: Raw media bytes to persist.
        storage_id: Storage owner identifier (a single safe path segment).
        thread_id: Thread the media belongs to.
        filename: Display filename hint (``title`` of a track, a URL base
            name); sanitized and kept as metadata only.
        mime_type: Known MIME type; guessed from the filename (then from the
            kind) when omitted.
        kind: Presentation kind of the media.

    Returns:
        Metadata pointing at the written file inside the media storage.

    Raises:
        AttachmentValidationError: On an unsafe storage id or a file larger
            than the per-kind size cap.
    """
    _validate_storage_id(storage_id)
    original_name = sanitize_filename(filename) if filename else ""
    if mime_type:
        resolved_mime = normalize_mime_type(mime_type)
    elif original_name:
        resolved_mime = guess_mime_type(original_name)
    else:
        resolved_mime = DEFAULT_MEDIA_MIME_TYPES[kind]
    if not _MIME_PATTERN.match(resolved_mime):
        resolved_mime = DEFAULT_MEDIA_MIME_TYPES[kind]

    size = len(data)
    cap = MAX_ATTACHMENT_BYTES[kind]
    if size > cap:
        raise AttachmentValidationError(
            f"Attachment is too large: {size} bytes exceeds the {kind} cap of {cap} bytes"
        )

    suffix = _safe_suffix(Path(original_name).suffix) if original_name else ""
    directory = ensure_attachment_dir(MEDIA_DIR_NAME, storage_id, thread_id)
    target = directory / f"{uuid.uuid4().hex}{suffix}"
    target.write_bytes(data)

    return AttachmentMeta(
        path=str(target),
        filename=original_name or Path(target).name,
        mime_type=resolved_mime,
        size=size,
        kind=kind,
    )


def validate_upload(
    path: str | Path,
    storage_id: str,
    thread_id: int,
    filename: str | None = None,
    mime_type: str | None = None,
    kind: AttachmentKind | None = None,
) -> AttachmentMeta:
    """Validate a user upload and move it to its backend-minted uuid name.

    The caller-supplied path is untrusted input: it must already sit inside the
    thread-scoped uploads directory the desktop created
    (``uploads/<storage_id>/<thread_id>/``). Validation canonicalizes the path,
    asserts the uploads-root prefix, rejects symlinks anywhere under the uploads
    root, enforces the size cap for the attachment kind and the mime allowlist,
    and finally renames the file to ``<uuid><ext>`` in the same directory. The
    original filename survives only inside the returned metadata.

    Args:
        path: Client-supplied absolute path of the copied upload file.
        storage_id: Storage owner identifier (a single safe path segment).
        thread_id: Thread the upload belongs to.
        filename: Original filename override; defaults to the basename of ``path``.
        mime_type: Client-supplied MIME type; guessed from the filename when omitted.
        kind: Explicit kind override; derived from the mime type when omitted.

    Returns:
        Metadata pointing at the renamed file inside the uploads storage.

    Raises:
        AttachmentValidationError: On any rule violation: unsafe storage id, missing
            file, symlink component, path outside the uploads root, oversized file,
            unknown or inconsistent mime type.
    """
    _validate_storage_id(storage_id)
    uploads_root = attachment_root(UPLOADS_DIR_NAME).resolve()

    source = Path(path)
    if source.is_symlink():
        raise AttachmentValidationError("Upload path is a symlink, which is not allowed")
    if not source.is_file():
        raise AttachmentValidationError("Upload file does not exist")

    resolved = source.resolve()
    try:
        resolved.relative_to(uploads_root)
    except ValueError as error:
        raise AttachmentValidationError("Upload path is outside the uploads root") from error

    _reject_symlinked_directories(source, uploads_root)

    original_name = sanitize_filename(filename if filename is not None else source.name)
    resolved_mime = normalize_mime_type(mime_type) if mime_type else guess_mime_type(original_name)
    resolved_kind = kind if kind is not None else kind_from_mime(resolved_mime)
    _validate_mime_for_kind(resolved_mime, resolved_kind)

    size = resolved.stat().st_size
    cap = MAX_ATTACHMENT_BYTES[resolved_kind]
    if size > cap:
        raise AttachmentValidationError(
            f"Attachment is too large: {size} bytes exceeds the {resolved_kind} cap of {cap} bytes"
        )

    suffix = _safe_suffix(source.suffix)
    target = ensure_attachment_dir(UPLOADS_DIR_NAME, storage_id, thread_id) / f"{uuid.uuid4().hex}{suffix}"
    os.replace(resolved, target)

    return AttachmentMeta(
        path=str(target),
        filename=original_name,
        mime_type=resolved_mime,
        size=size,
        kind=resolved_kind,
    )


def _validate_storage_id(storage_id: str) -> None:
    """Ensure a storage id is a single safe path segment.

    Args:
        storage_id: Storage owner identifier to check.

    Raises:
        AttachmentValidationError: If the id is empty or contains path separators,
            traversal segments or control characters.
    """
    if not storage_id or storage_id in {".", ".."} or "/" in storage_id or "\\" in storage_id:
        raise AttachmentValidationError(f"Invalid storage id: {storage_id!r}")
    if any(not character.isprintable() for character in storage_id):
        raise AttachmentValidationError(f"Invalid storage id: {storage_id!r}")


def _reject_symlinked_directories(source: Path, uploads_root: Path) -> None:
    """Ensure no directory component of the original upload path is a symlink.

    Symlinked directories below the uploads root are rejected even when their
    target still resolves inside the uploads root: the canonicalized path would
    otherwise silently move the upload to a different thread directory.

    Args:
        source: Original (not resolved) client-supplied upload path.
        uploads_root: Canonical uploads root directory.

    Raises:
        AttachmentValidationError: If any ancestor directory is a symlink.
    """
    unresolved_root = Path(application_settings.local_data_path) / UPLOADS_DIR_NAME
    for parent in source.parents:
        if parent.is_symlink():
            raise AttachmentValidationError("Upload path crosses a symlinked directory, which is not allowed")
        if parent == unresolved_root or parent.resolve() == uploads_root:
            break


def _validate_mime_for_kind(mime_type: str, kind: AttachmentKind) -> None:
    """Check a MIME type against the parseable format and the per-kind allowlist.

    Args:
        mime_type: Normalized MIME type to check.
        kind: Attachment kind the mime is claimed for.

    Raises:
        AttachmentValidationError: If the mime is not ``type/subshape`` parseable or
            does not belong to the allowlist of the claimed media kind.
    """
    if not _MIME_PATTERN.match(mime_type):
        raise AttachmentValidationError(f"Invalid or unknown MIME type: {mime_type!r}")
    allowlist = {
        "image": IMAGE_MIME_TYPES,
        "audio": AUDIO_MIME_TYPES,
        "video": VIDEO_MIME_TYPES,
    }.get(kind)
    if allowlist is not None and mime_type not in allowlist:
        raise AttachmentValidationError(f"MIME type {mime_type!r} does not match the {kind} attachment kind")


def _safe_suffix(suffix: str) -> str:
    """Normalize a filename suffix for the backend-minted uuid name.

    Args:
        suffix: Suffix of the original file, including the leading dot.

    Returns:
        A lowercase alphanumeric suffix capped at ``MAX_SUFFIX_LENGTH`` characters.
    """
    cleaned = _SUFFIX_PATTERN.sub("", suffix.lower()).lstrip(".")[: MAX_SUFFIX_LENGTH - 1]
    return f".{cleaned}" if cleaned else ""
