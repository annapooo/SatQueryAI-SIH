from typing import Dict, Any, List


class MockVQAModel:
    """Lightweight deterministic mock model for remote-sensing VQA during development."""

    def __init__(self):
        self.is_loaded = True

    def answer_query(self, query: str, image_path: str) -> Dict[str, Any]:
        query_lower = query.lower()
        if "count" in query_lower or "how many" in query_lower:
            answer = "Detected 14 distinct structures/features in the designated region."
            confidence = 0.92
        elif "water" in query_lower or "river" in query_lower or "lake" in query_lower:
            answer = "Water body identified along the eastern corridor with clear surface spectral signature."
            confidence = 0.89
        elif "building" in query_lower or "urban" in query_lower:
            answer = "Dense urban settlement observed with predominantly residential characteristics."
            confidence = 0.94
        elif "forest" in query_lower or "vegetation" in query_lower:
            answer = "High-density vegetation canopy detected with healthy NDVI signature."
            confidence = 0.91
        else:
            answer = f"Analysis of satellite scene confirms target features corresponding to query '{query}'."
            confidence = 0.88

        return {
            "answer": answer,
            "confidence": confidence,
            "observations": [
                "Optical resolution verified at 0.5m GSD",
                "Cloud cover estimated at < 2%",
                "Multi-spectral signature matches expected target class"
            ]
        }
