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
                "model_id": v.model_id,
                "device": v.device,
                "is_loaded": v.is_loaded,
                **meta,
            }
        return result


model_registry = ModelRegistry()
