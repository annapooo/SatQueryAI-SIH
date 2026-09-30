import shutil
from pathlib import Path
from typing import Optional
from app.core.config import settings
from app.core.logging import logger


def ensure_directories():
    """Ensure all required working directories exist."""
    for path in [settings.DATA_DIR, settings.UPLOAD_DIR, settings.OUTPUT_DIR, settings.DEMO_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    logger.info("Storage directories initialized successfully")


def save_upload_file(file_bytes: bytes, filename: str, subfolder: Optional[str] = None) -> Path:
    """Save an uploaded file to storage."""
    safe_filename = Path(filename).name
    target_dir = settings.UPLOAD_DIR
    if subfolder:
        target_dir = target_dir / subfolder
    target_dir.mkdir(parents=True, exist_ok=True)

    file_path = target_dir / safe_filename
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "wb") as f:
        f.write(file_bytes)
    return file_path
