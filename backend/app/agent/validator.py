from typing import List, Tuple
from pathlib import Path
from app.utils.files import is_allowed_image_format
from app.core.exceptions import ValidationError


class InputValidator:
    """Validates user query and input satellite images."""

    @staticmethod
    def validate(query: str, image_paths: List[str]) -> Tuple[bool, List[str]]:
        errors = []
        if not query or not query.strip():
            errors.append("Query string cannot be empty.")

        if not image_paths or len(image_paths) == 0:
            errors.append("At least one satellite image must be provided.")
        elif len(image_paths) > 2:
            errors.append("SatQuery AI currently accepts a maximum of 2 images (e.g. T1/T2 or Optical/SAR).")

        for path_str in image_paths:
            path = Path(path_str)
            if not path.exists():
                errors.append(f"Image path does not exist: {path_str}")
            elif not is_allowed_image_format(path_str):
                errors.append(f"Unsupported file format for {path_str}. Allowed: .png, .jpg, .jpeg, .tif, .tiff, .jp2")

        return len(errors) == 0, errors
