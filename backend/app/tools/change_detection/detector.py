from typing import Dict, Any
from app.models.base import BaseRemoteSensingModel
from app.tools.change_detection.mock_detector import MockChangeDetector


class ChangeDetector(BaseRemoteSensingModel):
    """Change detection model engine."""

    def __init__(self, model_id: str = "bitemporal-cd-default", device: str = "cpu"):
        super().__init__(model_id, device)
        self.detector = MockChangeDetector()
        self.is_loaded = True

    def load(self) -> None:
        self.is_loaded = True

    def predict(self, query: str, img_t1: str, img_t2: str) -> Dict[str, Any]:
        return self.detector.detect_changes(query, img_t1, img_t2)
