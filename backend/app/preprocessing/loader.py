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
            original_mode = img.mode
            original_format = img.format
            alpha_removed = False

            if img.mode == "RGBA":
                rgb_img = img.convert("RGB")
                arr = np.array(rgb_img)
                alpha_removed = True
                mode = "RGB"
            elif img.mode == "LA":
                l_img = img.convert("L")
                arr = np.array(l_img)
                alpha_removed = True
                mode = "L"
            else:
                arr = np.array(img)
                mode = img.mode
            filename_lower = path.name.lower()
            if "false_color" in filename_lower or "falsecolor" in filename_lower:
                representation = "sentinel2_false_color_render"
                calibrated_spectral = False
                calibrated_backscatter = False
            elif "sentinel-1" in filename_lower or "decibel_gamma0" in filename_lower or "gamma0" in filename_lower or "sar" in filename_lower:
                representation = "sentinel1_rendered_gamma0"
                calibrated_spectral = False
                calibrated_backscatter = False
            elif original_format in ["PNG", "JPEG", "JPG"] or path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                representation = "true_color_rgb_render"
                calibrated_spectral = False
                calibrated_backscatter = False
            else:
                representation = "raster_image"
                calibrated_spectral = False
                calibrated_backscatter = False

            metadata = {
                "format": original_format,
                "size": img.size,
                "mode": mode,
                "original_mode": original_mode,
                "alpha_removed": alpha_removed,
                "shape": arr.shape,
                "is_rendered_png": (original_format == "PNG") or (path.suffix.lower() == ".png"),
                "representation": representation,
                "calibrated_spectral": calibrated_spectral,
                "calibrated_backscatter": calibrated_backscatter,
            }
        return arr, metadata
