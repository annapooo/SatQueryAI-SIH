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
            from rasterio.enums import ColorInterp
            with rasterio.open(file_path) as src:
                data = src.read()
                bounds = src.bounds
                alpha_removed = False
                if src.count == 4 and ColorInterp.alpha in src.colorinterp:
                    data = data[:3]
                    alpha_removed = True

                meta = {
                    "crs": str(src.crs),
                    "bounds": {
                        "left": bounds.left,
                        "bottom": bounds.bottom,
                        "right": bounds.right,
                        "top": bounds.top,
                    },
                    "count": int(data.shape[0]),
                    "height": src.height,
                    "width": src.width,
                    "transform": [x for x in src.transform] if src.transform else None,
                    "alpha_removed": alpha_removed,
                    "is_multispectral": src.count >= 4 and not alpha_removed,
                }
                return data, meta
        except ImportError:
            logger.warning("Rasterio is not installed, falling back to basic loader")
            from app.preprocessing.loader import ImageLoader
            return ImageLoader.load(file_path)
