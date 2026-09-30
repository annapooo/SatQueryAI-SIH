from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from pathlib import Path
import uuid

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


class OpticalSARModelAdapter(BaseRemoteSensingModel, ABC):
    """
    Abstract Model Adapter interface for Optical + SAR multimodal models.
    Enables learned deep-learning models or baseline analytical algorithms
    to be plugged in interchangeability.
    """

    name: str = "optical_sar_base_adapter"
    version: str = "1.0.0"

    def __init__(self, model_id: Optional[str] = None, device: str = "cpu"):
        super().__init__(model_id or self.name, device)

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether the model is loaded/ready to execute inference."""
        pass

    def supported_modalities(self) -> List[str]:
        """List of supported sensor modalities."""
        return ["sentinel-1", "sentinel-2", "optical_rgb", "sar_intensity"]

    def load(self) -> None:
        pass

    @abstractmethod
    def predict(
        self,
        query: str,
        optical_path: str,
        sar_path: str,
        output_dir: Optional[str] = None,
        context: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Perform cross-modal analysis prediction."""
        pass


class AnalyticalOpticalSARModel(OpticalSARModelAdapter):
    """
    Default production analytical model executing:
      1. Calibrated Optical spectral index extraction (NDVI, NDWI, NDBI).
      2. Polarimetric SAR backscatter & texture extraction.
      3. Rule-based heuristic spatial fusion & land-cover indicator mapping.
      4. False-color classification composite artifact rendering.
    Operates without requiring external ML weights.
    """

    name: str = "optical_sar_analytical"
    version: str = "1.0.0"

    def __init__(self, model_id: Optional[str] = None, device: str = "cpu"):
        super().__init__(model_id or self.name, device)
        self.is_loaded = True

    def is_available(self) -> bool:
        return True

    def _load_raster(self, path_str: str):
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path_str}")

        if path.suffix.lower() in [".tif", ".tiff", ".gtif"]:
            try:
                arr, meta = GeoTIFFProcessor.read_geotiff(path)
                return arr, meta
            except Exception:
                pass

        arr, meta = ImageLoader.load(path)
        return arr, meta

    def predict(
        self,
        query: str,
        optical_path: str,
        sar_path: str,
        output_dir: Optional[str] = None,
        context: Optional[Any] = None,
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
                "model_used": self.name,
            }

        out_dir = Path(output_dir) if output_dir else settings.OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Load optical and SAR imagery
            optical_array, optical_meta = self._load_raster(optical_path)
            sar_array, sar_meta = self._load_raster(sar_path)

            # 2. Extract domain-specific features
            is_optical_multi = optical_meta.get("is_multispectral", False)
            optical_features = extract_optical_features(
                optical_array,
                is_multispectral=is_optical_multi,
                representation=optical_meta.get("representation"),
                filename=Path(optical_path).name,
            )
            sar_features = extract_sar_features(
                sar_array,
                representation=sar_meta.get("representation"),
                filename=Path(sar_path).name,
            )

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
                "model_used": self.name,
                "answer": fusion_payload["answer"],
                "confidence": fusion_payload["confidence"],
                "measured_features": fusion_payload["measured_features"],
                "heuristic_inference": fusion_payload["heuristic_inference"],
                "regions": classification_results.get("spatial_sectors", []),
                "visual_artifacts": [optical_path, sar_path, overlay_path],
                "overlay_path": overlay_path,
                "overlay_url": f"/outputs/{overlay_filename}",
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
                "model_used": self.name,
                "answer": f"Optical + SAR analysis failed during execution: {str(exc)}",
                "confidence": 0.0,
                "measured_features": {},
                "heuristic_inference": {},
                "regions": [],
                "visual_artifacts": [p for p in [optical_path, sar_path] if p and Path(p).exists()],
                "observations": [f"Execution error: {str(exc)}"],
                "fusion_metrics": {},
            }


class FutureDeepOpticalSARModel(OpticalSARModelAdapter):
    """
    Placeholder adapter for a future deep-learning multimodal Optical + SAR model
    (e.g., cross-attention transformer, multimodal fusion LLM).
    Reports unconfigured status gracefully without crashing.
    """

    name: str = "optical_sar_deep_model"
    version: str = "0.0.1-placeholder"

    def __init__(self, model_id: Optional[str] = None, device: str = "cpu", weights_path: Optional[str] = None):
        super().__init__(model_id or self.name, device)
        self.weights_path = weights_path
        self.is_loaded = False

    def is_available(self) -> bool:
        return bool(self.weights_path and Path(self.weights_path).exists())

    def predict(
        self,
        query: str,
        optical_path: str,
        sar_path: str,
        output_dir: Optional[str] = None,
        context: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if not self.is_available():
            return {
                "status": "not_configured",
                "model_used": self.name,
                "answer": "Future deep-learning Optical + SAR model weights are not configured. Please use the analytical multimodal model.",
                "confidence": 0.0,
                "measured_features": {},
                "heuristic_inference": {},
                "regions": [],
                "visual_artifacts": [],
                "observations": ["Model weights not found; deep model not configured."],
                "fusion_metrics": {},
            }

        # Future inference execution implementation
        return {
            "status": "success",
            "model_used": self.name,
            "answer": "Deep multimodal Optical+SAR inference output placeholder.",
            "confidence": 0.95,
        }
