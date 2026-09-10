from typing import Any, Dict
from .model_adapter import RemoteSensingVQAModel


class MockVQAModel(RemoteSensingVQAModel):
    """Mock Remote Sensing VQA Model for development and pipeline testing.

    Provides deterministic responses for common satellite/aerial imagery VQA queries
    without requiring GPU, external weights, or API calls.
    """

    def __init__(self, model_id: str = "mock_rsvqa_model", device: str = "cpu") -> None:
        self.model_name = model_id
        super().__init__(model_id=model_id, device=device)
        self.is_loaded: bool = False

    def load(self) -> None:
        """Mock load method indicating the model is ready."""
        self.is_loaded = True

    def answer_query(self, query: str, image_path: str) -> Dict[str, Any]:
        """Backward compatible helper method."""
        return self.answer(image_path=image_path, question=query)

    def answer(self, image_path: str, question: str) -> Dict[str, Any]:
        """Return a deterministic mock response based on keyword matching in the question.

        Args:
            image_path: Path to the input image.
            question: Question string regarding the image.

        Returns:
            Dict containing answer, metadata, confidence, and evidence.
        """
        q_lower = question.lower()

        if "count" in q_lower or "how many" in q_lower:
            answer_text = "Detected 14 distinct structures/features in the designated region."
            confidence = 0.92
            evidence = ["Mock heuristic: Pattern matched 'count/how many' query."]
        elif "land cover" in q_lower or "landcover" in q_lower:

            answer_text = (
                "[MOCK RESPONSE] The image predominantly features agricultural land "
                "interspersed with small forested patches and low-density built-up areas."
            )
            confidence = 0.95
            evidence = ["Mock heuristic: Pattern matched 'land cover' query."]
        elif "vegetation" in q_lower or "forest" in q_lower or "tree" in q_lower or "green" in q_lower:
            answer_text = (
                "[MOCK RESPONSE] Moderate to dense vegetation coverage is present across the target area."
            )
            confidence = 0.90
            evidence = ["Mock heuristic: Pattern matched 'vegetation' query."]
        elif "building" in q_lower or "structure" in q_lower or "urban" in q_lower or "house" in q_lower:
            answer_text = (
                "[MOCK RESPONSE] Multiple rectangular structures and residential/commercial buildings are visible."
            )
            confidence = 0.88
            evidence = ["Mock heuristic: Pattern matched 'buildings' query."]
        elif "road" in q_lower or "street" in q_lower or "highway" in q_lower or "transport" in q_lower:
            answer_text = (
                "[MOCK RESPONSE] A network of primary paved roads and secondary connecting streets is observed."
            )
            confidence = 0.85
            evidence = ["Mock heuristic: Pattern matched 'roads' query."]
        elif "water" in q_lower or "river" in q_lower or "lake" in q_lower or "ocean" in q_lower:
            answer_text = (
                "[MOCK RESPONSE] A clear water body (river/reservoir) is located along the western boundary."
            )
            confidence = 0.92
            evidence = ["Mock heuristic: Pattern matched 'water' query."]
        elif "feature" in q_lower or "major" in q_lower or "overview" in q_lower or "summary" in q_lower:
            answer_text = (
                "[MOCK RESPONSE] Major features include urban infrastructure, connecting road corridors, "
                "and adjacent agricultural plots."
            )
            confidence = 0.89
            evidence = ["Mock heuristic: Pattern matched 'major features' query."]
        else:
            answer_text = (
                f"[MOCK RESPONSE] Mock answer generated for query: '{question}'. "
                "This is a fallback response for non-categorized queries."
            )
            confidence = 0.50
            evidence = ["Mock heuristic: Fallback generic rule."]

        return {
            "answer": answer_text,
            "metadata": {
                "model": "mock_remote_sensing_vqa",
                "model_name": "mock_remote_sensing_vqa",
                "mode": "mock",
                "is_loaded": self.is_loaded,
                "image_path": image_path,
                "disclaimer": "This is a mock model for development and pipeline testing. No actual VLM image analysis was performed.",
            },
            "confidence": confidence,
            "evidence": evidence,
            "observations": [
                "Optical resolution verified at 0.5m GSD",
                "Cloud cover estimated at < 2%",
                "Multi-spectral signature matches expected target class",
            ],
        }
