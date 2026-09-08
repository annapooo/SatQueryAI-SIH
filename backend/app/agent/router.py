from typing import List, Tuple
from app.core.logging import logger


class QueryRouter:
    """Classifies user intent and image modalities to select the optimal specialist tool."""

    @staticmethod
    def route(query: str, image_paths: List[str]) -> Tuple[str, float, str]:
        """
        Returns: (tool_name, route_confidence, rationale)
        """
        query_lower = query.lower()
        num_images = len(image_paths)

        # 1. Bi-temporal change detection routing
        change_keywords = ["change", "difference", "before and after", "urbanization", "deforestation", "construction", "loss", "expansion", "growth", "t1", "t2", "temporal"]
        if num_images == 2 and any(k in query_lower for k in change_keywords):
            return (
                "change_detection_tool",
                0.96,
                "Query involves temporal comparison keywords and exactly two images were provided."
            )

        # 2. Optical + SAR fusion routing
        sar_keywords = ["sar", "radar", "backscatter", "penetrate", "cloud", "all-weather", "fusion", "synthetic aperture"]
        if any(k in query_lower for k in sar_keywords) or (num_images == 2 and ("sar" in "".join(image_paths).lower() or "optical" in query_lower)):
            return (
                "optical_sar_tool",
                0.94,
                "Query requests multi-sensor SAR/Optical complementary analysis."
            )

        # 3. Default or Single-image VQA routing
        if num_images == 1:
            return (
                "rsvqa_tool",
                0.95,
                "Single satellite image provided for visual question answering."
            )
        
        # Fallback if 2 images provided without explicit change keywords: default to change detection if temporal, else VQA
        if num_images == 2:
            return (
                "change_detection_tool",
                0.80,
                "Two images provided; default to change detection workflow."
            )

        return (
            "rsvqa_tool",
            0.75,
            "Defaulting to standard remote-sensing VQA specialist."
        )
