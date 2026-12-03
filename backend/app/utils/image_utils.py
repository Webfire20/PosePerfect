"""Image validation, upload storage, thumbnail, and base64 utilities."""

from __future__ import annotations

import base64
import binascii
import io
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import cv2
except ImportError:  # pragma: no cover - fallback when OpenCV is unavailable
    cv2 = None  # type: ignore[assignment]

from app.config import MAX_FILE_SIZE

VALID_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
VALID_IMAGE_CONTENT_TYPES: frozenset[str] = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "application/octet-stream"}
)
_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _has_valid_image_magic(header: bytes) -> bool:
    """Return True if leading bytes match JPEG or PNG signatures."""
    return header.startswith(_JPEG_MAGIC) or header.startswith(_PNG_MAGIC)


def validate_image(file: Any) -> bool:
    """
    Validate that an uploaded file, path, or byte buffer is a supported JPG/JPEG/PNG image.

    Args:
        file: FastAPI UploadFile, file-like object, file path (str/Path), or raw bytes.

    Returns:
        True if the file passes type, content-type, and size checks; False otherwise.
    """
    if file is None:
        return False

    # Case 1: Path or string path
    if isinstance(file, (str, Path)):
        path = Path(file)
        if path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            return False
        if path.exists():
            if not path.is_file():
                return False
            size = path.stat().st_size
            if size == 0 or size > MAX_FILE_SIZE:
                return False
            try:
                with Image.open(path) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError, ValueError):
                return False
        return True

    # Case 2: Raw bytes / bytearray
    if isinstance(file, (bytes, bytearray)):
        raw = bytes(file)
        if not raw or len(raw) > MAX_FILE_SIZE:
            return False
        if _has_valid_image_magic(raw[:16]):
            return True
        try:
            with Image.open(io.BytesIO(raw)) as img:
                return (img.format or "").upper() in {"JPEG", "JPG", "PNG"}
        except (UnidentifiedImageError, OSError, ValueError):
            return False

    # Case 3: UploadFile or file-like object
    has_filename_attr = hasattr(file, "filename")
    filename: Optional[str] = getattr(file, "filename", None) or getattr(file, "name", None)
    if filename:
        ext = Path(str(filename)).suffix.lower()
        if ext not in VALID_IMAGE_EXTENSIONS:
            return False
    elif has_filename_attr:
        return False

    content_type = getattr(file, "content_type", None)
    if content_type:
        normalized_ct = str(content_type).split(";")[0].strip().lower()
        if normalized_ct and normalized_ct not in VALID_IMAGE_CONTENT_TYPES:
            return False

    # Check underlying stream size (and magic header if unnamed) without altering position
    stream = getattr(file, "file", file)
    if hasattr(stream, "seek") and hasattr(stream, "tell"):
        try:
            current_pos = stream.tell()
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            if size == 0 or size > MAX_FILE_SIZE:
                stream.seek(current_pos, os.SEEK_SET)
                return False
            if not filename and hasattr(stream, "read"):
                stream.seek(0, os.SEEK_SET)
                raw = stream.read()
                stream.seek(current_pos, os.SEEK_SET)
                if isinstance(raw, (bytes, bytearray)):
                    raw_bytes = bytes(raw)
                    if not _has_valid_image_magic(raw_bytes[:16]):
                        try:
                            with Image.open(io.BytesIO(raw_bytes)) as img:
                                return (img.format or "").upper() in {"JPEG", "JPG", "PNG"}
                        except (UnidentifiedImageError, OSError, ValueError):
                            return False
                    return True
                return False
            stream.seek(current_pos, os.SEEK_SET)
        except (OSError, ValueError):
            pass
    elif not filename:
        return False

    return True


def _extract_extension(file: Any, default: str = ".jpg") -> str:
    """Resolve a safe lowercase image extension from a file object or path."""
    filename = getattr(file, "filename", None) or getattr(file, "name", None)
    if isinstance(file, (str, Path)):
        filename = str(file)
    if filename:
        ext = Path(str(filename)).suffix.lower()
        if ext in VALID_IMAGE_EXTENSIONS:
            return ext
    return default


def save_upload(file: Any, upload_dir: Union[str, Path]) -> str:
    """
    Save an uploaded file, stream, path, or raw bytes to upload_dir with a unique filename.

    Args:
        file: FastAPI UploadFile, BinaryIO stream, bytes, or source file path.
        upload_dir: Target directory where the file will be saved.

    Returns:
        Absolute/string path to the saved image file.
    """
    target_dir = Path(upload_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    ext = _extract_extension(file)
    dest_path = target_dir / f"{uuid.uuid4().hex}{ext}"

    if isinstance(file, (bytes, bytearray)):
        dest_path.write_bytes(bytes(file))
        return str(dest_path)

    if isinstance(file, (str, Path)):
        src_path = Path(file)
        shutil.copy2(src_path, dest_path)
        return str(dest_path)

    stream: Optional[BinaryIO] = getattr(file, "file", None)
    if stream is None and hasattr(file, "read"):
        stream = file

    if stream is None:
        raise TypeError(f"Unsupported upload object type: {type(file).__name__}")

    if hasattr(stream, "seek"):
        try:
            stream.seek(0)
        except (OSError, ValueError):
            pass

    data = stream.read()
    if isinstance(data, str):
        data = data.encode("utf-8")

    dest_path.write_bytes(data)

    if hasattr(stream, "seek"):
        try:
            stream.seek(0)
        except (OSError, ValueError):
            pass

    return str(dest_path)


def create_thumbnail(
    image_path: Union[str, Path],
    size: tuple[int, int] = (200, 200),
) -> str:
    """
    Create a JPEG thumbnail for an image file and save it under a thumbnails subdirectory.

    Args:
        image_path: Path to the source image.
        size: Maximum (width, height) bounding box for the thumbnail.

    Returns:
        String path to the created thumbnail image.
    """
    src_path = Path(image_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Source image does not exist: {src_path}")

    thumb_dir = src_path.parent / "thumbnails"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = thumb_dir / f"thumb_{src_path.stem}.jpg"

    resampling = (
        Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    )

    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        target_size = (max(1, int(size[0])), max(1, int(size[1])))
        img.thumbnail(target_size, resampling)
        img.save(thumb_path, format="JPEG", quality=85, optimize=True)

    return str(thumb_path)


def encode_image_base64(image_path: Union[str, Path]) -> str:
    """
    Read an image file from disk and return its base64-encoded UTF-8 string.

    Args:
        image_path: Path to the image file.

    Returns:
        Base64-encoded string of the raw image bytes.
    """
    src_path = Path(image_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Image file does not exist: {src_path}")
    return base64.b64encode(src_path.read_bytes()).decode("utf-8")


def decode_base64_image(base64_str: str) -> np.ndarray:
    """
    Decode a base64-encoded image string (with optional data URI prefix) into a BGR numpy array.

    Args:
        base64_str: Base64 image string.

    Returns:
        3-channel BGR numpy ndarray (uint8).
    """
    if not isinstance(base64_str, str) or not base64_str.strip():
        raise ValueError("base64_str must be a non-empty string.")

    payload = base64_str.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image payload.") from exc

    if cv2 is not None:
        buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if decoded is not None:
            return decoded

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            rgb = np.array(img.convert("RGB"), dtype=np.uint8)
            return rgb[:, :, ::-1].copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Failed to decode image from base64 payload.") from exc
