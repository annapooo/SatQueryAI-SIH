from app.models.base import BaseRemoteSensingModel

__all__ = ["BaseRemoteSensingModel", "ModelRegistry", "model_registry"]


def __getattr__(name: str):
    if name in ("ModelRegistry", "model_registry"):
        from app.models.registry import ModelRegistry, model_registry

        if name == "ModelRegistry":
            return ModelRegistry
        return model_registry
    raise AttributeError(f"module 'app.models' has no attribute '{name}'")

