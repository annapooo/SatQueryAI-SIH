import os
import uuid
from typing import Dict, Any, Optional
from pathlib import Path

from app.models.base import BaseRemoteSensingModel
from app.preprocessing.geotiff import GeoTIFFProcessor
from app.preprocessing.loader import ImageLoader
from app.core.config import settings
from app.tools.optical_sar.features import (
    extract_optical_features,
    extract_sar_features,
)
from app.tools.optical_sar.fusion import (
    classify_regions_heuristic,
    fuse_features,
    generate_fused_overlay,
)


class OpticalSARModelAdapter(BaseRemoteSensingModel):
    """
    Abstract Model Adapter interface for Optical + SAR multimodal analysis models.
    Allows learned deep-learning models (e.g. cross-modal transformers, diffusion-based fusion)
    to seamlessly replace baseline heuristic implementations.
    """

    def __init__(self, model_id: str = "optical-sar-baseline-v1", device: str = "cpu"):
        super().__init__(model_id, device)
        self.is_loaded = True

    def load(self) -> None:
        self.is_loaded = True

    def predict(
        self,
        query: str,
        optical_path: str,
        sar_path: str,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Perform cross-modal prediction."""
        raise NotImplementedError("Subclasses must implement predict()")


class BaselineHeuristicOpticalSARModel(OpticalSARModelAdapter):
    """
    Production baseline multimodal analysis engine executing:
      1. Calibrated Optical spectral index extraction (NDVI, NDWI, NDBI).
      2. Polarimetric SAR backscatter & texture extraction.
      3. Rule-based heuristic spatial fusion & land-cover indicator mapping.
      4. False-color classification composite artifact rendering.
    """

    def _load_raster(self, path_str: str):
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path_str}")

        try:
            arr, meta = GeoTIFFProcessor.read_geotiff(path)
            return arr, meta
        except Exception:
            arr, meta = ImageLoader.load(path)
            return arr, meta

    def predict(
        self,
        query: str,
        optical_path: str,
        sar_path: str,
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not optical_path or not sar_path:
            return {
                "answer": "Optical + SAR cross-modal analysis requires exactly two images (1 Optical and 1 SAR).",
                "confidence": 0.0,
                "status": "error",
                "measured_features": {},
                "heuristic_inference": {},
                "regions": [],
                "visual_artifacts": [],
                "observations": ["Missing input image path"],
            }

        out_dir = Path(output_dir) if output_dir else settings.OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Load optical and SAR imagery
            optical_array, optical_meta = self._load_raster(optical_path)
            sar_array, sar_meta = self._load_raster(sar_path)

            # 2. Extract domain-specific features
            optical_features = extract_optical_features(optical_array)
            sar_features = extract_sar_features(sar_array)

            # 3. Spatial heuristic classification
            classification_results = classify_regions_heuristic(
                optical_array=optical_array,
                sar_array=sar_array,
                optical_features=optical_features,
                sar_features=sar_features,
            )

            # 4. Generate fused visual artifact
            overlay_filename = f"fused_overlay_{uuid.uuid4().hex[:8]}.png"
            overlay_path = str(out_dir / overlay_filename)
            generate_fused_overlay(
                optical_array=optical_array,
                sar_array=sar_array,
                class_map=classification_results["class_map"],
                output_path=overlay_path,
            )

            # 5. Synthesize feature fusion results
            fusion_payload = fuse_features(
                optical_features=optical_features,
                sar_features=sar_features,
                classification_results=classification_results,
            )

            return {
                "status": "success",
                "answer": fusion_payload["answer"],
                "confidence": fusion_payload["confidence"],
                "measured_features": fusion_payload["measured_features"],
                "heuristic_inference": fusion_payload["heuristic_inference"],
                "regions": classification_results.get("spatial_sectors", []),
                "visual_artifacts": [optical_path, sar_path, overlay_path],
                "observations": fusion_payload["insights"],
                "fusion_metrics": {
                    "optical_channels": optical_features.get("channel_count", 0),
                    "sar_channels": sar_features.get("channel_count", 0),
                    "optical_crs": optical_meta.get("crs"),
                    "sar_crs": sar_meta.get("crs"),
                    "region_statistics": classification_results.get("region_statistics", {}),
                },
            }

        except Exception as exc:
            return {
                "status": "error",
                "answer": f"Optical + SAR analysis failed during execution: {str(exc)}",
                "confidence": 0.0,
                "measured_features": {},
                "heuristic_inference": {},
                "regions": [],
                "visual_artifacts": [p for p in [optical_path, sar_path] if p and Path(p).exists()],
                "observations": [f"Execution error: {str(exc)}"],
                "fusion_metrics": {},
            }

    # Backward compatibility method
    def analyze_fusion(self, query: str, optical_path: str, sar_path: str, output_dir: Optional[str] = None) -> Dict[str, Any]:
        return self.predict(query=query, optical_path=optical_path, sar_path=sar_path, output_dir=output_dir)


# Default alias
MockOpticalSARModel = BaselineHeuristicOpticalSARModel