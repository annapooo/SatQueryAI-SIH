from pathlib import Path
from typing import Union, Optional, Tuple, Dict, Any
import numpy as np
from app.core.logging import logger


class GeoTIFFProcessor:
    """Processor for reading geospatial raster files with CRS and bounding box."""

    @staticmethod
    def read_geotiff(file_path: Union[str, Path]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Read GeoTIFF raster dataset and spatial profile."""
        try:
            import rasterio
            with rasterio.open(file_path) as src:
                data = src.read()
                profile = src.profile.copy()
                bounds = src.bounds
                meta = {
                    "crs": str(src.crs),
                    "bounds": {
                        "left": bounds.left,
                        "bottom": bounds.bottom,
                        "right": bounds.right,
                        "top": bounds.top,
                    },
                    "count": src.count,
                    "height": src.height,
                    "width": src.width,
                    "transform": [x for x in src.transform] if src.transform else None,
                }
                return data, meta
        except ImportError:
            logger.warning("Rasterio is not installed, falling back to basic loader")
            from PIL import Image
            with Image.open(file_path) as img:
                arr = np.array(img)
                return arr, {"crs": None, "bounds": None}
