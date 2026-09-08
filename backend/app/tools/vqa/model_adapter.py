from typing import Dict, Any
from app.models.base import BaseRemoteSensingModel
from app.tools.vqa.mock_model import MockVQAModel


class VQAModelAdapter(BaseRemoteSensingModel):
    """Adapter bridging VQA tool with underlying ML model."""

    def __init__(self, model_id: str = "rsvqa-default", device: str = "cpu"):
        super().__init__(model_id, device)
        self.engine = MockVQAModel()
        self.is_loaded = True

    def load(self) -> None:
        self.is_loaded = True

    def predict(self, query: str, image_path: str) -> Dict[str, Any]:
        return self.engine.answer_query(query, image_path)
