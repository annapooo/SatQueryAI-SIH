import numpy as np
from typing import Tuple, Dict, Any


def fuse_optical_sar_arrays(
    optical: np.ndarray,
    sar: np.ndarray
) -> np.ndarray:
    """
    Fuse optical and SAR arrays into a multi-channel array.

    Optical channels are kept first, followed by SAR channels.
    """
    optical = np.asarray(optical)
    sar = np.asarray(sar)

    if sar.ndim == 2:
        sar = np.expand_dims(sar, axis=0)

    if optical.ndim == 2:
        optical = np.expand_dims(optical, axis=0)

    # Convert from (bands, H, W) to (H, W, bands)
    optical_hwc = np.moveaxis(optical, 0, -1)
    sar_hwc = np.moveaxis(sar, 0, -1)

    if optical_hwc.shape[:2] == sar_hwc.shape[:2]:
        return np.concatenate([optical_hwc, sar_hwc], axis=-1)

    return optical_hwc


def fuse_features(
    optical_features: Dict[str, Any],
    sar_features: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Combine extracted Optical and SAR features.

    Optical provides semantic/spectral information such as:
        - vegetation
        - water
        - built-up areas
        - brightness

    SAR provides radar/backscatter information such as:
        - VV
        - VH
        - VV/VH ratio
        - texture

    The result provides complementary cross-modal interpretation.
    """

    fusion: Dict[str, Any] = {
        "optical_features": optical_features,
        "sar_features": sar_features,
        "complementary_insights": []
    }

    # Optical interpretation
    vegetation = optical_features.get("vegetation_indicator", 0.0)
    water = optical_features.get("water_indicator", 0.0)
    built_up = optical_features.get("built_up_indicator", 0.0)

    if vegetation > 0.3:
        fusion["complementary_insights"].append(
            "Optical imagery indicates significant vegetation coverage."
        )

    if water > 0.2:
        fusion["complementary_insights"].append(
            "Optical spectral indices indicate water-rich regions."
        )

    if built_up > 0.2:
        fusion["complementary_insights"].append(
            "Optical spectral indices indicate built-up or urban areas."
        )

    # SAR interpretation
    if "vv" in sar_features:
        vv_mean = sar_features["vv"].get("mean", 0.0)

        fusion["complementary_insights"].append(
            f"SAR VV backscatter mean is {vv_mean:.2f}, "
            "providing structural and surface information."
        )

    if "vh" in sar_features:
        vh_mean = sar_features["vh"].get("mean", 0.0)

        fusion["complementary_insights"].append(
            f"SAR VH backscatter mean is {vh_mean:.2f}, "
            "providing additional scattering information."
        )

    if "vv_vh_ratio" in sar_features:
        ratio_mean = sar_features["vv_vh_ratio"].get("mean", 0.0)

        fusion["complementary_insights"].append(
            f"VV/VH ratio mean is {ratio_mean:.2f}, "
            "supporting cross-polarization analysis."
        )

    # Overall fusion interpretation
    fusion["fusion_summary"] = (
        "Optical features provide spectral and semantic context, "
        "while SAR features provide radar-based structural information. "
        "Together they provide complementary cross-modal evidence."
    )

    return fusion