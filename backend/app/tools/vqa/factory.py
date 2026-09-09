from typing import Optional
from .config import VQAConfig
from .mock_model import MockVQAModel
from .model_adapter import RemoteSensingVQAModel
from .real_adapter import RealRemoteSensingVQAModel


def get_vqa_model(config: Optional[VQAConfig] = None) -> RemoteSensingVQAModel:
    """Factory function returning the configured RemoteSensingVQAModel instance.

    Args:
        config: Optional VQAConfig instance. Loads from environment variables if omitted.

    Returns:
        RemoteSensingVQAModel instance (MockVQAModel or RealRemoteSensingVQAModel).
    """
    if config is None:
        config = VQAConfig.from_env()

    if config.mock_mode:
        model = MockVQAModel()
        model.load()
        return model
    else:
        model = RealRemoteSensingVQAModel(config=config)
        model.load()
        return model
