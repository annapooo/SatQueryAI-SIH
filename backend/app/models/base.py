from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseRemoteSensingModel(ABC):
    """Abstract base class for all remote-sensing model adapters."""

    def __init__(self, model_id: str, device: str = "cpu"):
        self.model_id = model_id
        self.device = device
        self.is_loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load weights into memory/device."""
        pass

    @abstractmethod
    def predict(self, *args, **kwargs) -> Dict[str, Any]:
        """Perform model inference."""
        pass
