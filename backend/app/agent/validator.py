from typing import List, Tuple, Dict, Any
from pathlib import Path
from app.utils.files import is_allowed_image_format


class InputValidator:
    """Validates user query string, satellite image inputs, and constraints."""

    @staticmethod
    def validate(query: str, image_paths: List[str]) -> Tuple[bool, List[str]]:
        errors: List[str] = []

        if not query or not query.strip():
            errors.append("Query string cannot be empty.")

        if not image_paths or len(image_paths) == 0:
            errors.append("At least one satellite image path must be provided.")
        elif len(image_paths) > 2:
            errors.append("SatQuery AI currently accepts a maximum of 2 images.")

        for p_str in (image_paths or []):
            p = Path(p_str)
            if not p.exists():
                errors.append(f"Image path does not exist: {p_str}")
            elif not is_allowed_image_format(p_str):
                errors.append(f"Unsupported image format for: {p_str}")

        return len(errors) == 0, errors
