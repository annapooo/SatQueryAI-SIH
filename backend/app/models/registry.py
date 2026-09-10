from typing import Dict, Type, Optional, Any
from app.models.base import BaseRemoteSensingModel
from app.core.exceptions import ModelNotFoundError
from app.core.logging import logger
from app.tools.optical_sar.model import (
    AnalyticalOpticalSARModel,
    FutureDeepOpticalSARModel,
)


class ModelRegistry:
    """Central registry for ML/DL and analytical remote-sensing models."""

    def __init__(self):
        self._models: Dict[str, BaseRemoteSensingModel] = {}
        self._model_metadata: Dict[str, Dict[str, Any]] = {}
        self._register_default_models()

    def _register_default_models(self) -> None:
        """Register initial baseline and future model adapters."""
        analytical = AnalyticalOpticalSARModel()
        self.register(
            model_id="optical_sar_analytical",
            model_instance=analytical,
            metadata={
                "name": "optical_sar_analytical",
                "type": "analytical_multimodal",
                "modalities": ["sentinel-1", "sentinel-2"],
                "dataset": "BigEarthNet",
                "status": "available",
            },
        )

        future_deep = FutureDeepOpticalSARModel()
        self.register(
            model_id="optical_sar_deep_model",
            model_instance=future_deep,
            metadata={
                "name": "optical_sar_deep_model",
                "type": "deep_multimodal_transformer",
                "modalities": ["sentinel-1", "sentinel-2"],
                "dataset": "BigEarthNet",
                "status": "not_configured",
            },
        )

        # Register active VQA model
        try:
            from app.tools.vqa.factory import get_vqa_model, get_vqa_status
            vqa_status = get_vqa_status()
            vqa_instance = get_vqa_model()
            self.register(
                model_id="vqa_model",
                model_instance=vqa_instance,
                metadata={
                    "name": vqa_status["model_name"],
                    "type": "vision_language_model",
                    "backend": vqa_status.get("backend", "smolvlm"),
                    "mode": vqa_status["mode"],
                    "target_model": vqa_status["target_model"],
                    "device": vqa_status["device"],
                    "dtype": vqa_status["dtype"],
                    "status": vqa_status["status"],
                },
            )
        except Exception as exc:
            logger.warning(f"Could not register VQA model in ModelRegistry: {exc}")

    def register(
        self,
        model_id: str,
        model_instance: BaseRemoteSensingModel,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._models[model_id] = model_instance
        self._model_metadata[model_id] = metadata or {
            "name": model_id,
            "status": "available" if getattr(model_instance, "is_available", lambda: model_instance.is_loaded)() else "not_configured",
        }
        logger.info(f"Registered model: {model_id}")

    def get(self, model_id: str) -> BaseRemoteSensingModel:
        if model_id not in self._models:
            raise ModelNotFoundError(f"Model '{model_id}' is not registered.")
        return self._models[model_id]

    def list_models(self) -> Dict[str, dict]:
        result = {}
        for k, v in self._models.items():
            meta = self._model_metadata.get(k, {})
            result[k] = {
                "model_id": getattr(v, "model_id", k),
                "device": getattr(v, "device", "cpu"),
                "is_loaded": getattr(v, "is_loaded", False),
                **meta,
            }
        return result


model_registry = ModelRegistry()
