from abc import ABC, abstractmethod
from typing import Any, Dict


class RemoteSensingVQAModel(ABC):
    """Abstract base class interface for Remote-Sensing VQA models."""

    @abstractmethod
    def load(self) -> None:
        """Load the model and required resources into memory."""
        pass

    @abstractmethod
    def answer(self, image_path: str, question: str) -> Dict[str, Any]:
        """Answer a question regarding a remote-sensing image.

        Args:
            image_path: Absolute or relative file path to the image.
            question: The natural language question text.

        Returns:
            Dictionary containing answer, metadata, confidence, and evidence.
        """
        pass

    def predict(self, query: str, image_path: str) -> Dict[str, Any]:
        """Backward-compatible alias for answer method."""
        return self.answer(image_path=image_path, question=query)


class VQAModelAdapter(RemoteSensingVQAModel):
    """Adapter bridging VQA tool with underlying ML engine."""

    def __init__(self, engine: RemoteSensingVQAModel = None):
        if engine is None:
            from .factory import get_vqa_model

            engine = get_vqa_model()
        self.engine = engine
        self.is_loaded = getattr(engine, "is_loaded", True)

    def load(self) -> None:
        self.engine.load()
        self.is_loaded = True

    def answer(self, image_path: str, question: str) -> Dict[str, Any]:
        return self.engine.answer(image_path=image_path, question=question)
