from typing import Dict, Type, Optional
from app.models.base import BaseRemoteSensingModel
from app.core.exceptions import ModelNotFoundError
from app.core.logging import logger


class ModelRegistry:
    """Central registry for ML/DL models."""

    def __init__(self):
        self._models: Dict[str, BaseRemoteSensingModel] = {}

    def _ensure_default_models(self):
        if "google/paligemma2-3b-pt-224" not in self._models:
            try:
                from app.tools.vqa.model_adapter import VQAModelAdapter
                self.register("google/paligemma2-3b-pt-224", VQAModelAdapter())
            except Exception as e:
                logger.warning(f"Failed to register VQAModelAdapter: {e}")

    def register(self, model_id: str, model_instance: BaseRemoteSensingModel) -> None:
        self._models[model_id] = model_instance
        logger.info(f"Registered model: {model_id}")

    def get(self, model_id: str) -> BaseRemoteSensingModel:
        self._ensure_default_models()
        if model_id not in self._models:
            raise ModelNotFoundError(f"Model '{model_id}' is not registered.")
        return self._models[model_id]

    def list_models(self) -> Dict[str, dict]:
        self._ensure_default_models()
        return {
            k: {
                "model_id": v.model_id,
                "device": v.device,
                "is_loaded": v.is_loaded
            }
            for k, v in self._models.items()
        }


model_registry = ModelRegistry()
