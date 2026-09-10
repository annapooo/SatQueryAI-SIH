from abc import abstractmethod
from typing import Any, Dict
from app.models.base import BaseRemoteSensingModel


class RemoteSensingVQAModel(BaseRemoteSensingModel):
    """Abstract base class interface for Remote-Sensing VQA models."""

    def __init__(self, model_id: str = "rsvqa_model", device: str = "cpu"):
        super().__init__(model_id=model_id, device=device)
        self.is_loaded = False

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

    def predict(self, *args, **kwargs) -> Dict[str, Any]:
        """Predict implementation fulfilling BaseRemoteSensingModel contract."""
        query = kwargs.get("query") or (args[0] if len(args) > 0 else "")
        image_path = kwargs.get("image_path") or (args[1] if len(args) > 1 else "")
        return self.answer(image_path=image_path, question=query)


class VQAModelAdapter(RemoteSensingVQAModel):
    """Adapter bridging VQA tool with underlying ML engine."""

    def __init__(self, engine: RemoteSensingVQAModel = None):
        if engine is None:
            from .factory import get_vqa_model

            engine = get_vqa_model()
        self.engine = engine
        super().__init__(
            model_id=getattr(engine, "model_id", "vqa_adapter"),
            device=getattr(engine, "device", "cpu"),
        )
        self.is_loaded = getattr(engine, "is_loaded", True)

    def load(self) -> None:
        self.engine.load()
        self.is_loaded = True

    def answer(self, image_path: str, question: str) -> Dict[str, Any]:
        return self.engine.answer(image_path=image_path, question=question)
