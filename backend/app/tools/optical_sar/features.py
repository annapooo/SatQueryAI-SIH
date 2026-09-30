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
    is_multispectral: Optional[bool] = None,
    representation: Optional[str] = None,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extract optical spectral features, false-color visual heuristics, and indices.

    Explicitly distinguishes between:
      - Raw/Calibrated Multispectral rasters (with genuine NIR/SWIR bands)
      - Rendered False-Color Visualizations (e.g. Sentinel-2 NIR->Red composites)
      - Rendered True-Color Visualizations (standard RGB)
    """
    arr = _to_chw(optical_array)
    num_channels = int(arr.shape[0])
    height, width = arr.shape[1], arr.shape[2]

    # Detect or validate optical representation
    fn_lower = (filename or "").lower()
    if representation:
        opt_repr = representation
    elif "false_color" in fn_lower or "falsecolor" in fn_lower:
        opt_repr = "sentinel2_false_color_render"
    elif is_multispectral is True or (num_channels >= 5 and "rgb" not in fn_lower):
        opt_repr = "calibrated_multispectral"
    else:
        opt_repr = "true_color_rgb_render"

    calibrated_spectral = (opt_repr == "calibrated_multispectral") or (is_multispectral is True)

    # Map bands from user list or default conventions
    if band_names and len(band_names) >= num_channels:
        names_lower = [name.lower().strip() for name in band_names[:num_channels]]
        band_map = {name: i for i, name in enumerate(names_lower)}
    else:
        # Determine band mapping based on channel count and multispectral designation
        if num_channels == 1:
            band_map = {"panchromatic": 0, "grayscale": 0}
        elif num_channels == 3:
            band_map = {"red": 0, "green": 1, "blue": 2}
        elif num_channels == 4:
            if calibrated_spectral:
                band_map = {"red": 0, "green": 1, "blue": 2, "nir": 3}
            else:
                # 4-channel visual image (e.g. RGBA) without verified NIR band
                band_map = {"red": 0, "green": 1, "blue": 2}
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
    nir = get_band("nir") if calibrated_spectral else None
    swir = get_band("swir") if calibrated_spectral else None

    # 1. Band-by-band spectral statistics
    band_stats = {}
    for i in range(num_channels):
        b_name = band_names[i] if (band_names and i < len(band_names)) else f"band_{i+1}"
        band_stats[b_name] = _stats(arr[i])

    features: Dict[str, Any] = {
        "representation": opt_repr,
        "optical_representation": opt_repr,
        "calibrated_spectral": calibrated_spectral,
        "nir_available": nir is not None,
        "swir_available": swir is not None,
        "channel_count": num_channels,
        "spatial_dimensions": {"height": height, "width": width},
        "overall_brightness": round(float(np.mean(arr)), 4) if arr.size else 0.0,
        "band_statistics": band_stats,
        "indices": {},
    }

    # 2. NDVI (only calculated if calibrated NIR and Red exist)
    if red is not None and nir is not None and calibrated_spectral:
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
        reason_detail = (
            "input is a rendered RGB/false-color visual product without calibrated NIR band"
            if not calibrated_spectral
            else f"required bands ({', '.join(missing)}) not present in image ({num_channels} channels available)"
        )
        features["indices"]["NDVI"] = {
            "feature": "NDVI",
            "status": "unavailable",
            "reason": reason_detail,
        }

    # 3. NDWI (only calculated if calibrated NIR and Green exist)
    if green is not None and nir is not None and calibrated_spectral:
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
        reason_detail = (
            "input is a rendered RGB/false-color visual product without calibrated NIR band"
            if not calibrated_spectral
            else f"required bands ({', '.join(missing)}) not present in image ({num_channels} channels available)"
        )
        features["indices"]["NDWI"] = {
            "feature": "NDWI",
            "status": "unavailable",
            "reason": reason_detail,
        }

    # 4. NDBI (only calculated if calibrated SWIR and NIR exist)
    if swir is not None and nir is not None and calibrated_spectral:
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
        reason_detail = (
            "input is a rendered RGB/false-color visual product without calibrated SWIR/NIR bands"
            if not calibrated_spectral
            else f"required bands ({', '.join(missing)}) not present in image ({num_channels} channels available)"
        )
        features["indices"]["NDBI"] = {
            "feature": "NDBI",
            "status": "unavailable",
            "reason": reason_detail,
        }

    # 5. False-color vegetation evidence heuristic (for Sentinel-2 false-color NIR->Red composites)
    if opt_repr in ["sentinel2_false_color_render", "false_color_render"] and red is not None and green is not None:
        fc_veg_signal = _safe_ratio(red, (green + blue if blue is not None else green) / (2.0 if blue is not None else 1.0))
        features["false_color_vegetation_evidence"] = {
            "feature": "false_color_vegetation_evidence",
            "status": "calculated",
            "description": "Visualization-derived heuristic from Sentinel-2 false-color composite (rendered NIR->Red dominance), not a calibrated spectral index.",
            "statistics": _stats(fc_veg_signal),
            "vegetation_fraction": round(float(np.mean(fc_veg_signal > 0.15)), 4),
        }
    else:
        features["false_color_vegetation_evidence"] = {
            "feature": "false_color_vegetation_evidence",
            "status": "unavailable",
            "reason": "Input image is not a Sentinel-2 false-color visualization composite.",
        }

    # 6. Visible RGB heuristics if multispectral NIR is absent
    if red is not None and green is not None and blue is not None and not calibrated_spectral:
        green_red_diff = _safe_ratio(green, red)
        features["visible_rgb_metrics"] = {
            "green_red_contrast": _stats(green_red_diff),
            "dominant_channel": ["red", "green", "blue"][int(np.argmax([np.mean(red), np.mean(green), np.mean(blue)]))],
        }

    return features


def extract_sar_features(
    sar_array: np.ndarray,
    polarizations: Optional[List[str]] = None,
    representation: Optional[str] = None,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extract SAR backscatter features, polarization ratios, and spatial texture.

    Distinguishes between calibrated physical radar backscatter (dB) and
    rendered SAR visual products (e.g. grayscale gamma0 PNG).
    """
    arr = _to_chw(sar_array)
    num_channels = int(arr.shape[0])
    height, width = arr.shape[1], arr.shape[2]

    # Detect SAR representation
    fn_lower = (filename or "").lower()
    if representation:
        sar_repr = representation
    elif "sentinel-1" in fn_lower or "gamma0" in fn_lower or "decibel_gamma0" in fn_lower or fn_lower.endswith(".png"):
        sar_repr = "sentinel1_rendered_gamma0"
    else:
        sar_repr = "sentinel1_rendered_gamma0"

    calibrated_backscatter = (sar_repr == "calibrated_sar")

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

    # Calculate dB backscatter stats only if data is calibrated physical linear
    vv_valid = vv_arr[vv_arr > 0]
    vv_db_stats = None
    if calibrated_backscatter and vv_valid.size > 0 and np.max(vv_valid) > 1.0:
        vv_db = 10.0 * np.log10(np.clip(vv_valid, 1e-6, None))
        vv_db_stats = _stats(vv_db)

    features: Dict[str, Any] = {
        "representation": sar_repr,
        "sar_representation": sar_repr,
        "calibrated_backscatter": calibrated_backscatter,
        "channel_count": num_channels,
        "spatial_dimensions": {"height": height, "width": width},
        "backscatter_statistics": _stats(arr),
        "relative_intensity_statistics": _stats(arr),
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