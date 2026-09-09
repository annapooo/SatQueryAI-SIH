import numpy as np
from typing import Dict, Any, List, Optional, Union, Tuple


def _to_chw(arr: np.ndarray) -> np.ndarray:
    """Ensure array is in (channels, height, width) format and float32."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        return arr[np.newaxis, ...]
    elif arr.ndim == 3:
        # If (H, W, C) where C <= 16 and H, W > C, transpose to (C, H, W)
        if arr.shape[2] <= 16 and arr.shape[0] > arr.shape[2] and arr.shape[1] > arr.shape[2]:
            return np.transpose(arr, (2, 0, 1))
        return arr
    raise ValueError(f"Unsupported array dimension: {arr.ndim}")


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calculate normalized difference ratio (a - b) / (a + b) avoiding division by zero."""
    denominator = a + b
    out = np.zeros_like(a, dtype=np.float32)
    mask = np.abs(denominator) > 1e-7
    np.divide(a - b, denominator, out=out, where=mask)
    return out


def _stats(array: np.ndarray) -> Dict[str, float]:
    """Calculate comprehensive statistics for a valid raster array."""
    values = np.asarray(array, dtype=np.float32)
    valid = values[np.isfinite(values)]

    if valid.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}

    return {
        "mean": round(float(np.mean(valid)), 4),
        "std": round(float(np.std(valid)), 4),
        "min": round(float(np.min(valid)), 4),
        "max": round(float(np.max(valid)), 4),
        "median": round(float(np.median(valid)), 4),
    }


def extract_optical_features(
    optical_array: np.ndarray,
    band_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Extract optical spectral features and indices with graceful handling for missing bands.

    Supported indices:
      - NDVI: (NIR - Red) / (NIR + Red)  -> requires NIR and Red
      - NDWI: (Green - NIR) / (Green + NIR) -> requires Green and NIR
      - NDBI: (SWIR - NIR) / (SWIR + NIR) -> requires SWIR and NIR
      - Spectral statistics per band (mean, std, min, max, median)

    If required bands are missing, returns explicit status: 'unavailable' with reason.
    """
    arr = _to_chw(optical_array)
    num_channels = int(arr.shape[0])
    height, width = arr.shape[1], arr.shape[2]

    # Map bands from user list or default conventions
    if band_names and len(band_names) >= num_channels:
        names_lower = [name.lower().strip() for name in band_names[:num_channels]]
        band_map = {name: i for i, name in enumerate(names_lower)}
    else:
        # Heuristic default based on channel count
        if num_channels == 1:
            band_map = {"panchromatic": 0, "grayscale": 0}
        elif num_channels == 3:
            band_map = {"red": 0, "green": 1, "blue": 2}
        elif num_channels == 4:
            band_map = {"red": 0, "green": 1, "blue": 2, "nir": 3}
        elif num_channels >= 5:
            band_map = {"red": 0, "green": 1, "blue": 2, "nir": 3, "swir": 4}
        else:
            band_map = {}

    def get_band(name: str) -> Optional[np.ndarray]:
        idx = band_map.get(name)
        if idx is not None and idx < num_channels:
            return arr[idx]
        return None

    red = get_band("red")
    green = get_band("green")
    blue = get_band("blue")
    nir = get_band("nir")
    swir = get_band("swir")

    # 1. Band-by-band spectral statistics
    band_stats = {}
    for i in range(num_channels):
        b_name = band_names[i] if (band_names and i < len(band_names)) else f"band_{i+1}"
        band_stats[b_name] = _stats(arr[i])

    features: Dict[str, Any] = {
        "channel_count": num_channels,
        "spatial_dimensions": {"height": height, "width": width},
        "overall_brightness": round(float(np.mean(arr)), 4) if arr.size else 0.0,
        "band_statistics": band_stats,
        "indices": {},
    }

    # 2. NDVI
    if red is not None and nir is not None:
        ndvi_arr = _safe_ratio(nir, red)
        features["indices"]["NDVI"] = {
            "feature": "NDVI",
            "status": "calculated",
            "formula": "(NIR - Red) / (NIR + Red)",
            "statistics": _stats(ndvi_arr),
            "vegetation_fraction": round(float(np.mean(ndvi_arr > 0.3)), 4),
        }
    else:
        missing = []
        if red is None:
            missing.append("Red")
        if nir is None:
            missing.append("NIR")
        features["indices"]["NDVI"] = {
            "feature": "NDVI",
            "status": "unavailable",
            "reason": f"required bands ({', '.join(missing)}) not present in image ({num_channels} channels available)",
        }

    # 3. NDWI
    if green is not None and nir is not None:
        ndwi_arr = _safe_ratio(green, nir)
        features["indices"]["NDWI"] = {
            "feature": "NDWI",
            "status": "calculated",
            "formula": "(Green - NIR) / (Green + NIR)",
            "statistics": _stats(ndwi_arr),
            "water_fraction": round(float(np.mean(ndwi_arr > 0.2)), 4),
        }
    else:
        missing = []
        if green is None:
            missing.append("Green")
        if nir is None:
            missing.append("NIR")
        features["indices"]["NDWI"] = {
            "feature": "NDWI",
            "status": "unavailable",
            "reason": f"required bands ({', '.join(missing)}) not present in image ({num_channels} channels available)",
        }

    # 4. NDBI
    if swir is not None and nir is not None:
        ndbi_arr = _safe_ratio(swir, nir)
        features["indices"]["NDBI"] = {
            "feature": "NDBI",
            "status": "calculated",
            "formula": "(SWIR - NIR) / (SWIR + NIR)",
            "statistics": _stats(ndbi_arr),
            "built_up_fraction": round(float(np.mean(ndbi_arr > 0.0)), 4),
        }
    else:
        missing = []
        if swir is None:
            missing.append("SWIR")
        if nir is None:
            missing.append("NIR")
        features["indices"]["NDBI"] = {
            "feature": "NDBI",
            "status": "unavailable",
            "reason": f"required bands ({', '.join(missing)}) not present in image ({num_channels} channels available)",
        }

    # 5. Visible RGB heuristics if multispectral NIR is absent
    if red is not None and green is not None and blue is not None and nir is None:
        # Visible Green/Red contrast ratio
        green_red_diff = _safe_ratio(green, red)
        features["visible_rgb_metrics"] = {
            "green_red_contrast": _stats(green_red_diff),
            "dominant_channel": ["red", "green", "blue"][int(np.argmax([np.mean(red), np.mean(green), np.mean(blue)]))],
        }

    return features


def extract_sar_features(
    sar_array: np.ndarray,
    polarizations: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Extract SAR backscatter features, polarization ratios, and spatial texture.

    Supported features:
      - VV backscatter statistics
      - VH backscatter statistics (if available)
      - VV/VH polarization ratio (if dual-pol available)
      - Spatial texture / backscatter gradient statistics
    """
    arr = _to_chw(sar_array)
    num_channels = int(arr.shape[0])
    height, width = arr.shape[1], arr.shape[2]

    # Map polarizations
    if polarizations and len(polarizations) >= num_channels:
        pols_lower = [p.lower().strip() for p in polarizations[:num_channels]]
        pol_map = {p: i for i, p in enumerate(pols_lower)}
    else:
        if num_channels == 1:
            pol_map = {"vv": 0, "intensity": 0}
        else:
            pol_map = {"vv": 0, "vh": 1}

    vv_arr = arr[pol_map["vv"]] if "vv" in pol_map and pol_map["vv"] < num_channels else arr[0]
    vh_arr = arr[pol_map["vh"]] if "vh" in pol_map and pol_map["vh"] < num_channels else None

    # Calculate dB backscatter stats if data is linear
    vv_valid = vv_arr[vv_arr > 0]
    vv_db_stats = None
    if vv_valid.size > 0 and np.max(vv_valid) > 1.0:
        vv_db = 10.0 * np.log10(np.clip(vv_valid, 1e-6, None))
        vv_db_stats = _stats(vv_db)

    features: Dict[str, Any] = {
        "channel_count": num_channels,
        "spatial_dimensions": {"height": height, "width": width},
        "backscatter_statistics": _stats(arr),
        "polarizations": {},
    }

    # VV
    features["polarizations"]["VV"] = {
        "feature": "VV",
        "status": "calculated",
        "linear_statistics": _stats(vv_arr),
        "db_statistics": vv_db_stats or _stats(vv_arr),
    }

    # VH
    if vh_arr is not None:
        vh_valid = vh_arr[vh_arr > 0]
        vh_db_stats = None
        if vh_valid.size > 0 and np.max(vh_valid) > 1.0:
            vh_db = 10.0 * np.log10(np.clip(vh_valid, 1e-6, None))
            vh_db_stats = _stats(vh_db)

        features["polarizations"]["VH"] = {
            "feature": "VH",
            "status": "calculated",
            "linear_statistics": _stats(vh_arr),
            "db_statistics": vh_db_stats or _stats(vh_arr),
        }

        # VV/VH Ratio
        denom = np.clip(np.abs(vh_arr), 1e-7, None)
        ratio_linear = vv_arr / denom
        features["polarizations"]["VV_VH_ratio"] = {
            "feature": "VV_VH_ratio",
            "status": "calculated",
            "formula": "VV / VH",
            "statistics": _stats(ratio_linear),
        }
    else:
        features["polarizations"]["VH"] = {
            "feature": "VH",
            "status": "unavailable",
            "reason": f"VH polarization band not present (SAR image has {num_channels} channel)",
        }
        features["polarizations"]["VV_VH_ratio"] = {
            "feature": "VV_VH_ratio",
            "status": "unavailable",
            "reason": "VV/VH ratio requires both VV and VH polarization channels",
        }

    # Texture / spatial variation
    if vv_arr.size > 0 and vv_arr.ndim == 2:
        gx = np.diff(vv_arr, axis=1) if vv_arr.shape[1] > 1 else np.array([])
        gy = np.diff(vv_arr, axis=0) if vv_arr.shape[0] > 1 else np.array([])
        grad = np.concatenate([gx.ravel(), gy.ravel()]) if (gx.size or gy.size) else np.array([])
        features["texture"] = {
            "gradient_mean": round(float(np.mean(np.abs(grad))), 4) if grad.size else 0.0,
            "gradient_std": round(float(np.std(grad)), 4) if grad.size else 0.0,
        }

    return features