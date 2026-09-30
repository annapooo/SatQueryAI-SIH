import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
from app.tools.optical_sar.features import _to_chw, _safe_ratio, _stats


def align_optical_sar_rasters(
    optical_array: np.ndarray,
    sar_array: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ensure Optical and SAR arrays are spatial dimension aligned (H, W).
    Returns (optical_chw, sar_chw).
    """
    opt_chw = _to_chw(optical_array)
    sar_chw = _to_chw(sar_array)

    h_opt, w_opt = opt_chw.shape[1], opt_chw.shape[2]
    h_sar, w_sar = sar_chw.shape[1], sar_chw.shape[2]

    if (h_opt, w_opt) == (h_sar, w_sar):
        return opt_chw, sar_chw

    # Resize SAR channels to match optical grid
    resized_sar_channels = []
    for c in range(sar_chw.shape[0]):
        pil_chan = Image.fromarray(sar_chw[c].astype(np.float32))
        resized = pil_chan.resize((w_opt, h_opt), Image.Resampling.BILINEAR)
        resized_sar_channels.append(np.array(resized))

    sar_aligned = np.stack(resized_sar_channels, axis=0)
    return opt_chw, sar_aligned


def classify_regions_heuristic(
    optical_array: np.ndarray,
    sar_array: np.ndarray,
    optical_features: Dict[str, Any],
    sar_features: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Perform pixel-level multi-sensor heuristic fusion.

    Classes:
      - 1: Likely Water (low SAR specular backscatter + positive NDWI or low NIR/brightness)
      - 2: Likely Vegetation (high Optical NDVI / greenness + moderate SAR volume scatter)
      - 3: Likely Built-up (high SAR double-bounce backscatter + high Optical texture/NDBI)
      - 0: Uncertain (conflicting or unclassifiable pixels)
    """
    opt_chw, sar_chw = align_optical_sar_rasters(optical_array, sar_array)
    H, W = opt_chw.shape[1], opt_chw.shape[2]
    total_pixels = float(H * W)

    # Normalize SAR VV to 0-1 range
    sar_vv = sar_chw[0]
    sar_min, sar_max = np.percentile(sar_vv, 2), np.percentile(sar_vv, 98)
    sar_norm = np.clip((sar_vv - sar_min) / max(sar_max - sar_min, 1e-5), 0.0, 1.0)

    # Check band availability from optical features
    ndvi_status = optical_features.get("indices", {}).get("NDVI", {}).get("status") == "calculated"
    ndwi_status = optical_features.get("indices", {}).get("NDWI", {}).get("status") == "calculated"
    ndbi_status = optical_features.get("indices", {}).get("NDBI", {}).get("status") == "calculated"

    # Extract optical bands if available
    red = opt_chw[0]
    green = opt_chw[1] if opt_chw.shape[0] > 1 else opt_chw[0]
    blue = opt_chw[2] if opt_chw.shape[0] > 2 else opt_chw[0]

    # Check optical representation and indicators
    opt_repr = optical_features.get("representation", "")
    is_false_color = (
        opt_repr in ["sentinel2_false_color_render", "false_color_render"]
        or optical_features.get("false_color_vegetation_evidence", {}).get("status") == "calculated"
    )

    # Compute continuous indicators only when genuine spectral bands are available
    if ndvi_status and opt_chw.shape[0] >= 4:
        nir = opt_chw[3]
        ndvi = _safe_ratio(nir, red)
    else:
        nir = None
        ndvi = None

    if ndwi_status and nir is not None:
        ndwi = _safe_ratio(green, nir)
    else:
        ndwi = None

    if ndbi_status and opt_chw.shape[0] >= 5 and nir is not None:
        swir = opt_chw[4]
        ndbi = _safe_ratio(swir, nir)
        has_ndbi = True
    else:
        swir = None
        ndbi = None
        has_ndbi = False

    # Classification logic
    if ndwi is not None:
        mask_water = (sar_norm < 0.25) & ((ndwi > 0.05) | (sar_norm < 0.15))
    else:
        mask_water = (sar_norm < 0.15)

    if ndvi is not None:
        mask_veg = (ndvi > 0.25) & (sar_norm >= 0.20) & (sar_norm <= 0.70) & (~mask_water)
    elif is_false_color:
        fc_veg = _safe_ratio(red, (green + blue if opt_chw.shape[0] > 2 else green) / (2.0 if opt_chw.shape[0] > 2 else 1.0))
        mask_veg = (fc_veg > 0.15) & (sar_norm >= 0.20) & (sar_norm <= 0.70) & (~mask_water)
    else:
        green_red = _safe_ratio(green, red)
        mask_veg = (green_red > 0.25) & (sar_norm >= 0.20) & (sar_norm <= 0.70) & (~mask_water)

    if has_ndbi and ndbi is not None:
        mask_built = (
            (sar_norm > 0.65)
            & (ndbi > 0.0)
            & (~mask_water)
            & (~mask_veg)
        )
    else:
        mask_built = (
            (sar_norm > 0.80)
            & (~mask_water)
            & (~mask_veg)
        )

    # Mask integer codes: 0=Uncertain, 1=Water, 2=Vegetation, 3=Built-up
    class_map = np.zeros((H, W), dtype=np.uint8)
    class_map[mask_water] = 1
    class_map[mask_veg] = 2
    class_map[mask_built] = 3

    pct_water = round(float(np.sum(mask_water) / total_pixels * 100.0), 2)
    pct_veg = round(float(np.sum(mask_veg) / total_pixels * 100.0), 2)
    pct_built = round(float(np.sum(mask_built) / total_pixels * 100.0), 2)
    pct_uncertain = round(max(0.0, 100.0 - (pct_water + pct_veg + pct_built)), 2)

    # Quadrant spatial localization
    h_half, w_half = H // 2, W // 2
    quadrants = {
        "northwestern": class_map[:h_half, :w_half],
        "northeastern": class_map[:h_half, w_half:],
        "southwestern": class_map[h_half:, :w_half],
        "southeastern": class_map[h_half:, w_half:],
    }

    regions_summary: List[Dict[str, Any]] = []
    for quad_name, sub_map in quadrants.items():
        if sub_map.size == 0:
            continue
        sub_total = float(sub_map.size)
        w_sub = float(np.sum(sub_map == 1) / sub_total * 100.0)
        v_sub = float(np.sum(sub_map == 2) / sub_total * 100.0)
        b_sub = float(np.sum(sub_map == 3) / sub_total * 100.0)

        dominant_class = "mixed/uncertain"
        max_pct = max(w_sub, v_sub, b_sub)
        if max_pct > 30.0:
            if max_pct == w_sub:
                dominant_class = "likely water"
            elif max_pct == v_sub:
                dominant_class = "likely vegetation"
            elif max_pct == b_sub:
                dominant_class = "likely built-up"

        regions_summary.append({
            "sector": quad_name,
            "dominant_pattern": dominant_class,
            "water_pct": round(w_sub, 1),
            "vegetation_pct": round(v_sub, 1),
            "built_up_pct": round(b_sub, 1),
        })

    # Confidence calculation based on band availability & signal clarity
    has_multispectral = opt_chw.shape[0] >= 4 and optical_features.get("calibrated_spectral", False)
    has_dual_pol = sar_chw.shape[0] >= 2
    base_conf = 0.80
    if has_multispectral:
        base_conf += 0.08
    if has_dual_pol:
        base_conf += 0.06
    if pct_uncertain < 25.0:
        base_conf += 0.03
    confidence = round(min(0.97, max(0.65, base_conf)), 2)

    return {
        "class_map": class_map,
        "region_statistics": {
            "likely_water_percentage": pct_water,
            "likely_vegetation_percentage": pct_veg,
            "likely_built_up_percentage": pct_built,
            "uncertain_percentage": pct_uncertain,
        },
        "spatial_sectors": regions_summary,
        "confidence": confidence,
        "ndbi_available": has_ndbi,
    }


def generate_fused_overlay(
    optical_array: np.ndarray,
    sar_array: np.ndarray,
    class_map: np.ndarray,
    output_path: str,
) -> str:
    """
    Generate and save a visual RGB false-color classification composite overlay.
    """
    opt_chw, sar_chw = align_optical_sar_rasters(optical_array, sar_array)
    H, W = opt_chw.shape[1], opt_chw.shape[2]

    # Base RGB image
    if opt_chw.shape[0] >= 3:
        r, g, b = opt_chw[0], opt_chw[1], opt_chw[2]
        r_norm = np.clip((r - np.min(r)) / max(np.ptp(r), 1e-5) * 255.0, 0, 255).astype(np.uint8)
        g_norm = np.clip((g - np.min(g)) / max(np.ptp(g), 1e-5) * 255.0, 0, 255).astype(np.uint8)
        b_norm = np.clip((b - np.min(b)) / max(np.ptp(b), 1e-5) * 255.0, 0, 255).astype(np.uint8)
        base_rgb = np.stack([r_norm, g_norm, b_norm], axis=-1)
    else:
        gray = np.clip((opt_chw[0] - np.min(opt_chw[0])) / max(np.ptp(opt_chw[0]), 1e-5) * 255.0, 0, 255).astype(np.uint8)
        base_rgb = np.stack([gray, gray, gray], axis=-1)

    # Colorize classes:
    # 1 (Water) -> Cyan/Blue [0, 180, 255]
    # 2 (Vegetation) -> Green [34, 197, 94]
    # 3 (Built-up) -> Red/Orange [239, 68, 68]
    overlay_rgb = base_rgb.copy()
    overlay_rgb[class_map == 1] = (0.5 * overlay_rgb[class_map == 1] + 0.5 * np.array([0, 180, 255])).astype(np.uint8)
    overlay_rgb[class_map == 2] = (0.5 * overlay_rgb[class_map == 2] + 0.5 * np.array([34, 197, 94])).astype(np.uint8)
    overlay_rgb[class_map == 3] = (0.5 * overlay_rgb[class_map == 3] + 0.5 * np.array([239, 68, 68])).astype(np.uint8)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(overlay_rgb)
    img.save(output_path, format="PNG")
    return str(output_path)


def fuse_features(
    optical_features: Dict[str, Any],
    sar_features: Dict[str, Any],
    classification_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Synthesize measured features, heuristic inference, and multi-sensor explanation.
    """
    reg_stats = classification_results.get("region_statistics", {}) if classification_results else {}
    sectors = classification_results.get("spatial_sectors", []) if classification_results else []
    confidence = classification_results.get("confidence", 0.85) if classification_results else 0.85

    # Build human-readable explanations
    insights = []
    opt_repr = optical_features.get("representation", "")
    calibrated_spectral = optical_features.get("calibrated_spectral", False)
    calibrated_sar = sar_features.get("calibrated_backscatter", False)
    opt_channels = optical_features.get("channel_count", 0)
    sar_channels = sar_features.get("channel_count", 0)

    # Lead description
    if opt_repr in ["sentinel2_false_color_render", "false_color_render"]:
        opt_desc = "Sentinel-2 false-color visualization provides relative vegetation/color evidence;"
    elif not calibrated_spectral:
        opt_desc = f"Optical visual data ({opt_channels} RGB channels) provides surface color evidence;"
    else:
        opt_desc = f"Calibrated optical multispectral data ({opt_channels} spectral bands) provides surface spectral reflectance;"

    if not calibrated_sar:
        sar_desc = "Sentinel-1 rendered SAR imagery provides relative radar-intensity/structural evidence."
    else:
        sar_desc = f"Calibrated SAR data ({sar_channels} pols) provides structural roughness and cloud-penetrating backscatter."

    insights.append(f"{opt_desc} {sar_desc}")

    # Vegetation observation
    fc_info = optical_features.get("false_color_vegetation_evidence", {})
    ndvi_info = optical_features.get("indices", {}).get("NDVI", {})

    if fc_info.get("status") == "calculated":
        fc_mean = fc_info.get("statistics", {}).get("mean", 0.0)
        insights.append(
            f"Sentinel-2 false-color visual vegetation evidence mean is {fc_mean:.2f} "
            f"(visualization-derived heuristic from rendered NIR->Red composite; not a calibrated NDVI)."
        )
    elif ndvi_info.get("status") == "calculated":
        mean_ndvi = ndvi_info.get("statistics", {}).get("mean", 0.0)
        insights.append(f"Measured optical NDVI mean is {mean_ndvi:.2f}, indicating healthy canopy across target parcels.")
    else:
        insights.append("NDVI calculation unavailable (calibrated multispectral NIR band not present in rendered optical image).")

    # SAR VV intensity observation
    sar_vv = sar_features.get("polarizations", {}).get("VV", {})
    if sar_vv.get("status") == "calculated":
        vv_mean = sar_vv.get("linear_statistics", {}).get("mean", 0.0)
        if calibrated_sar:
            insights.append(f"Measured SAR VV calibrated backscatter mean is {vv_mean:.2f} dB.")
        else:
            insights.append(f"Measured SAR VV mean relative intensity: {vv_mean:.2f} (input-scale rendered visualization value; not interpreted as calibrated dB).")

    # Sector summary
    sector_texts = []
    for s in sectors:
        if s["dominant_pattern"] != "mixed/uncertain":
            sector_texts.append(f"higher {s['dominant_pattern']} probability in the {s['sector']} sector ({s['water_pct'] if 'water' in s['dominant_pattern'] else (s['vegetation_pct'] if 'vegetation' in s['dominant_pattern'] else s['built_up_pct'])}%)")

    loc_desc = ", ".join(sector_texts) if sector_texts else "mixed land-cover distribution across quadrants"
    answer_text = (
        f"The fused Optical and SAR cross-modal analysis indicates {loc_desc}. "
        f"Overall scene surface composition is estimated at ~{reg_stats.get('likely_water_percentage', 0)}% likely water, "
        f"~{reg_stats.get('likely_built_up_percentage', 0)}% likely built-up infrastructure, and "
        f"~{reg_stats.get('likely_vegetation_percentage', 0)}% likely vegetation."
    )

    return {
        "measured_features": {
            "optical": optical_features,
            "sar": sar_features,
        },
        "heuristic_inference": {
            "methodology": "Multi-Sensor Rule-Based Spectral-Backscatter Heuristic Fusion",
            "disclaimer": "Semantic categorization is derived via rule-based multi-sensor heuristic fusion, not a trained neural network.",
            "ndbi_available": classification_results.get("ndbi_available", False) if classification_results else False,
            "region_statistics": reg_stats,
            "spatial_sectors": sectors,
        },
        "answer": answer_text,
        "confidence": confidence,
        "insights": insights,
    }