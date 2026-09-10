from typing import List, Optional
from pydantic import BaseModel, Field
from app.agent.context import AnalysisContext


class RoutingDecision(BaseModel):
    """Structured routing decision output from QueryRouter."""
    task: str  # "vqa" | "change_analysis" | "optical_sar" | "captioning" | "grounding"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    reason: str
    selected_tools: List[str] = Field(default_factory=list)


class QueryRouter:
    """
    Deterministic Query Router for SatQuery AI.
    Classifies intent and modality constraints into concrete task domains.
    """

    SUPPORTED_TASKS = {
        "vqa": ["rsvqa_tool"],
        "change_analysis": ["change_detection"],
        "optical_sar": ["optical_sar_tool"],
    }

    # Reserved tasks for future extension
    RESERVED_TASKS = {
        "captioning": ["captioning_tool"],
        "grounding": ["grounding_tool"],
    }

    CAPTIONING_KEYWORDS = [
        "describe",
        "description",
        "caption",
        "scene description",
        "summarize image",
        "summary of image",
    ]

    GROUNDING_KEYWORDS = [
        "localize",
        "grounding",
        "bounding box",
        "bbox",
        "detect and locate",
    ]

    CHANGE_KEYWORDS = [
        "change",
        "changed",
        "before",
        "after",
        "increase",
        "decrease",
        "difference",
        "temporal",
        "dates",
        "two dates",
        "between these images",
        "has the land cover changed",
        "urbanization",
        "newly constructed",
        "timeline",
    ]

    OPTICAL_SAR_KEYWORDS = [
        "optical",
        "sar",
        "radar",
        "multisensor",
        "both sensors",
        "both images",
        "cross-modal",
        "cross modal",
        "backscatter",
        "polarization",
        "fusion",
        "vegetation, water and built-up",
        "vegetation, water",
        "spectral and radar",
        "sentinel-1",
        "sentinel-2",
        "s1",
        "s2",
        "ndvi",
        "ndwi",
        "ndbi",
    ]

    @classmethod
    def route(cls, context: AnalysisContext) -> RoutingDecision:
        query_lower = context.query.lower().strip()
        num_images = context.image_count

        # 0. Explicit manual override via metadata (if specified and not 'auto')
        explicit_task = context.metadata.get("task") or context.metadata.get("mode")
        if explicit_task and explicit_task != "auto":
            if explicit_task in cls.SUPPORTED_TASKS:
                return RoutingDecision(
                    task=explicit_task,
                    confidence=1.0,
                    reason=f"Manual capability override requested: '{explicit_task}'",
                    selected_tools=cls.SUPPORTED_TASKS[explicit_task],
                )
            if explicit_task in cls.RESERVED_TASKS:
                return RoutingDecision(
                    task=explicit_task,
                    confidence=1.0,
                    reason=f"Manual capability override requested: '{explicit_task}'",
                    selected_tools=cls.RESERVED_TASKS[explicit_task],
                )

        # 1. Captioning / scene description intent
        if any(kw in query_lower for kw in cls.CAPTIONING_KEYWORDS):
            return RoutingDecision(
                task="captioning",
                confidence=0.95,
                reason="Scene captioning requested from natural-language query.",
                selected_tools=cls.RESERVED_TASKS["captioning"],
            )

        # 2. Visual grounding / object localization intent
        if any(kw in query_lower for kw in cls.GROUNDING_KEYWORDS):
            return RoutingDecision(
                task="grounding",
                confidence=0.95,
                reason="Visual grounding/localization requested from natural-language query.",
                selected_tools=cls.RESERVED_TASKS["grounding"],
            )

        # 3. Two images with explicit Change / Temporal language
        has_change_kw = any(kw in query_lower for kw in cls.CHANGE_KEYWORDS)
        if num_images >= 2 and has_change_kw:
            return RoutingDecision(
                task="change_analysis",
                confidence=0.96,
                reason="Two temporal comparison images + change analysis query.",
                selected_tools=cls.SUPPORTED_TASKS["change_analysis"],
            )

        # 4. Optical + SAR / Complementary sensor query (2 images with sensor keywords or cross-modal pair)
        has_optical_sar_kw = any(kw in query_lower for kw in cls.OPTICAL_SAR_KEYWORDS)
        if (num_images >= 2 and (has_optical_sar_kw or context.cross_modal_pair)) or ("sar" in query_lower and "optical" in query_lower):
            return RoutingDecision(
                task="optical_sar",
                confidence=0.95,
                reason="Complementary optical/SAR analysis requested on multimodal image pair.",
                selected_tools=cls.SUPPORTED_TASKS["optical_sar"],
            )

        # 5. Single image visual question answering (VQA)
        if num_images == 1:
            return RoutingDecision(
                task="vqa",
                confidence=0.95,
                reason="Single satellite image + visual question.",
                selected_tools=cls.SUPPORTED_TASKS["vqa"],
            )

        # 6. Fallback for 2 images
        if num_images >= 2:
            if any(w in query_lower for kw in ["compare", "difference", "between", "versus", "vs"] for w in [kw]):
                return RoutingDecision(
                    task="change_analysis",
                    confidence=0.85,
                    reason="Comparative query with image pair; routed to change analysis.",
                    selected_tools=cls.SUPPORTED_TASKS["change_analysis"],
                )
            return RoutingDecision(
                task="optical_sar",
                confidence=0.80,
                reason="Two images provided without temporal markers; routed to multimodal fusion analysis.",
                selected_tools=cls.SUPPORTED_TASKS["optical_sar"],
            )

        # 7. Fallback for general queries
        return RoutingDecision(
            task="vqa",
            confidence=0.70,
            reason="Single visual query; routed to Remote-Sensing VQA.",
            selected_tools=cls.SUPPORTED_TASKS["vqa"],
        )
