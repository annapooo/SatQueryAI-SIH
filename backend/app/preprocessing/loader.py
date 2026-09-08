from pathlib import Path
from typing import Union, Tuple
import numpy as np
from PIL import Image
from app.core.logging import logger


class ImageLoader:
    """Helper class to load optical and geospatial images."""

    @staticmethod
    def load(file_path: Union[str, Path]) -> Tuple[np.ndarray, dict]:
        """Load image and return numpy array and basic metadata."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found at {path}")
        
        with Image.open(path) as img:
            arr = np.array(img)
            metadata = {
                "format": img.format,
                "size": img.size,
                "mode": img.mode,
                "shape": arr.shape,
            }
        return arr, metadata
