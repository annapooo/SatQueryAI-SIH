from typing import Dict, Any

from app.preprocessing.geotiff import GeoTIFFProcessor
from app.tools.optical_sar.features import (
    extract_optical_features,
    extract_sar_features,
)
from app.tools.optical_sar.fusion import fuse_features


class MockOpticalSARModel:
    """
    Baseline Optical + SAR feature-fusion engine.

    The class name is kept as MockOpticalSARModel so that the
    existing tool interface does not need to change.
    """

    def analyze_fusion(
        self,
        query: str,
        optical_path: str,
        sar_path: str,
    ) -> Dict[str, Any]:

        if not optical_path or not sar_path:
            return {
                "answer": "Both Optical and SAR images are required.",
                "confidence": 0.0,
                "fusion_metrics": {},
                "observations": [],
            }

        try:
            # Load Optical image
            optical_array, optical_meta = (
                GeoTIFFProcessor.read_geotiff(optical_path)
            )

            # Load SAR image
            sar_array, sar_meta = (
                GeoTIFFProcessor.read_geotiff(sar_path)
            )

            # Extract features
            optical_features = extract_optical_features(optical_array)
            sar_features = extract_sar_features(sar_array)

            # Fuse Optical + SAR features
            fusion_result = fuse_features(
                optical_features,
                sar_features,
            )

            observations = fusion_result.get(
                "complementary_insights",
                [],
            )

            # Build human-readable answer
            answer_parts = [
                "Optical + SAR cross-modal analysis completed."
            ]

            if "vegetation_indicator" in optical_features:
                vegetation = optical_features["vegetation_indicator"]
                answer_parts.append(
                    f"Vegetation indicator: {vegetation:.2f}"
                )

            if "water_indicator" in optical_features:
                water = optical_features["water_indicator"]
                answer_parts.append(
                    f"Water indicator: {water:.2f}"
                )

            if "built_up_indicator" in optical_features:
                built_up = optical_features["built_up_indicator"]
                answer_parts.append(
                    f"Built-up indicator: {built_up:.2f}"
                )

            if "vv" in sar_features:
                vv_mean = sar_features["vv"]["mean"]
                answer_parts.append(
                    f"SAR VV mean backscatter: {vv_mean:.2f}"
                )

            if "vh" in sar_features:
                vh_mean = sar_features["vh"]["mean"]
                answer_parts.append(
                    f"SAR VH mean backscatter: {vh_mean:.2f}"
                )

            answer_parts.append(
                "Optical provides spectral/land-cover context, "
                "while SAR provides radar-based structural information."
            )

            return {
                "answer": " ".join(answer_parts),
                "confidence": 0.85,
                "fusion_metrics": {
                    "optical_band_count": optical_features.get(
                        "band_count",
                        0,
                    ),
                    "sar_band_count": sar_features.get(
                        "band_count",
                        0,
                    ),
                    "optical_brightness": optical_features.get(
                        "brightness",
                        0.0,
                    ),
                    "optical_crs": optical_meta.get("crs"),
                    "sar_crs": sar_meta.get("crs"),
                    "fusion_completed": True,
                },
                "observations": observations,
                "optical_features": optical_features,
                "sar_features": sar_features,
                "fusion": fusion_result,
            }

        except Exception as exc:
            return {
                "answer": f"Optical + SAR analysis failed: {exc}",
                "confidence": 0.0,
                "fusion_metrics": {},
                "observations": [],
            }