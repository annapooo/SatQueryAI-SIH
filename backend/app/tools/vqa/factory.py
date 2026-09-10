from typing import Optional, Dict, Any
from .config import VQAConfig
from .mock_model import MockVQAModel
from .model_adapter import RemoteSensingVQAModel
from .real_adapter import RealRemoteSensingVQAModel
from .smolvlm_adapter import SmolVLMRemoteSensingVQAModel

_vqa_model_instance: Optional[RemoteSensingVQAModel] = None


def get_vqa_model(config: Optional[VQAConfig] = None, force_reload: bool = False) -> RemoteSensingVQAModel:
    """Factory function returning the configured RemoteSensingVQAModel instance.

    Args:
        config: Optional VQAConfig instance. Loads from environment variables if omitted.
        force_reload: Force re-instantiation and loading of the model.

    Returns:
        RemoteSensingVQAModel instance (MockVQAModel, SmolVLMRemoteSensingVQAModel, or RealRemoteSensingVQAModel).
    """
    global _vqa_model_instance
    if _vqa_model_instance is not None and not force_reload:
        return _vqa_model_instance

    cfg = config or VQAConfig.from_env()

    if cfg.mock_mode:
        model = MockVQAModel()
        model.load()
        _vqa_model_instance = model
        return model
    elif cfg.vqa_backend == "paligemma":
        model = RealRemoteSensingVQAModel(config=cfg)
        _vqa_model_instance = model
        return model
    else:
        # Default lightweight local CPU backend
        model = SmolVLMRemoteSensingVQAModel(config=cfg)
        _vqa_model_instance = model
        return model


def get_vqa_status() -> Dict[str, Any]:
    """Return runtime configuration and availability status of the VQA engine."""
    cfg = VQAConfig.from_env()
    model = get_vqa_model(cfg)
    is_real = not cfg.mock_mode
    is_loaded = getattr(model, "is_loaded", False)
    load_error = getattr(model, "_load_error", None)

    return {
        "backend": cfg.vqa_backend if is_real else "mock",
        "mode": "real" if is_real else "mock",
        "mock_mode": cfg.mock_mode,
        "model_name": cfg.model_name if is_real else "mock_remote_sensing_vqa",
        "configured_model": cfg.model_name,
        "target_model": cfg.model_name,
        "device": cfg.device,
        "dtype": cfg.dtype,
        "is_loaded": is_loaded,
        "status": "ready" if (is_loaded or (is_real and not load_error)) else ("load_error" if load_error else "mock_ready"),
        "error": load_error,
        "prompt_template": cfg.prompt_template,
    }
