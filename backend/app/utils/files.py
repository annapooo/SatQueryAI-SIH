from pathlib import Path

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".jp2"}


def get_file_extension(filename: str) -> str:
    """Return the lowercase file extension."""
    return Path(filename).suffix.lower()


def is_allowed_image_format(filename: str) -> bool:
    """Check if the given filename has an allowed extension."""
    return get_file_extension(filename) in ALLOWED_EXTENSIONS
