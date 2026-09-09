import numpy as np
from typing import Dict, Any


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calculate a normalized ratio while avoiding division by zero."""
    denominator = a + b
    return np.divide(
        a - b,
        denominator,
        out=np.zeros_like(a, dtype=np.float32),
        where=np.abs(denominator) > 1e-10,
    )


def _stats(array: np.ndarray) -> Dict[str, float]:
    """Basic statistics for a raster array."""
    values = np.asarray(array, dtype=np.float32)
    valid = values[np.isfinite(values)]

    if valid.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    return {
        "mean": round(float(np.mean(valid)), 4),
        "std": round(float(np.std(valid)), 4),
        "min": round(float(np.min(valid)), 4),
        "max": round(float(np.max(valid)), 4),
    }


def extract_optical_features(
    optical_array: np.ndarray,
    band_names: list[str] | None = None,
) -> Dict[str, Any]:
    """
    Extract optical spectral features.

    Expected input shape:
        (bands, height, width)

    Supported bands:
        Red, Green, NIR and optionally SWIR.

    If band_names are not supplied, common multispectral ordering is assumed:
        band 1 = Red
        band 2 = Green
        band 3 = Blue
        band 4 = NIR
        band 5 = SWIR
    """
    arr = np.asarray(optical_array, dtype=np.float32)

    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]

    features: Dict[str, Any] = {
        "band_count": int(arr.shape[0]),
        "brightness": round(float(np.mean(arr)), 4) if arr.size else 0.0,
        "statistics": _stats(arr),
    }

    # Use explicit names when supplied, otherwise standard multispectral order.
    if band_names:
        names = [name.lower() for name in band_names]
        band_map = {name: i for i, name in enumerate(names)}
    else:
        band_map = {
            "red": 0,
            "green": 1,
            "blue": 2,
            "nir": 3,
            "swir": 4,
        }

    def get_band(name: str):
        index = band_map.get(name)
        if index is None or index >= arr.shape[0]:
            return None
        return arr[index]

    red = get_band("red")
    green = get_band("green")
    nir = get_band("nir")
    swir = get_band("swir")

    # NDVI = (NIR - Red) / (NIR + Red)
    if red is not None and nir is not None:
        ndvi = _safe_ratio(nir, red)
        features["ndvi"] = _stats(ndvi)
        features["vegetation_indicator"] = round(float(np.mean(ndvi > 0.3)), 4)

    # NDWI = (Green - NIR) / (Green + NIR)
    if green is not None and nir is not None:
        ndwi = _safe_ratio(green, nir)
        features["ndwi"] = _stats(ndwi)
        features["water_indicator"] = round(float(np.mean(ndwi > 0.2)), 4)

    # NDBI = (SWIR - NIR) / (SWIR + NIR)
    if nir is not None and swir is not None:
        ndbi = _safe_ratio(swir, nir)
        features["ndbi"] = _stats(ndbi)
        features["built_up_indicator"] = round(float(np.mean(ndbi > 0.0)), 4)

    return features


def extract_sar_features(sar_array: np.ndarray) -> Dict[str, Any]:
    """
    Extract SAR features.

    Expected input shape:
        (bands, height, width)

    Convention:
        band 1 = VV
        band 2 = VH (if available)
    """
    arr = np.asarray(sar_array, dtype=np.float32)

    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]

    vv = arr[0] if arr.shape[0] >= 1 else np.array([])
    vh = arr[1] if arr.shape[0] >= 2 else None

    features: Dict[str, Any] = {
        "band_count": int(arr.shape[0]),
        "vv": _stats(vv),
        "backscatter": _stats(arr),
    }

    if vh is not None:
        features["vh"] = _stats(vh)

        # VV/VH ratio
        ratio = np.divide(
            vv,
            vh,
            out=np.zeros_like(vv, dtype=np.float32),
            where=np.abs(vh) > 1e-10,
        )

        features["vv_vh_ratio"] = _stats(ratio)

    # Basic texture/spatial variation
    if vv.size:
        gx = np.diff(vv, axis=1) if vv.ndim == 2 and vv.shape[1] > 1 else np.array([])
        gy = np.diff(vv, axis=0) if vv.ndim == 2 and vv.shape[0] > 1 else np.array([])

        texture_values = np.concatenate(
            [gx.ravel(), gy.ravel()]
        ) if gx.size or gy.size else np.array([])

        features["texture"] = {
            "gradient_mean": round(
                float(np.mean(np.abs(texture_values))),
                4,
            ) if texture_values.size else 0.0,
            "gradient_std": round(
                float(np.std(texture_values)),
                4,
            ) if texture_values.size else 0.0,
        }

    return features