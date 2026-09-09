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

    CHANGE_KEYWORDS = [
        "change",
        "changed",
        "before",
        "after",
        "increase",
        "decrease",
        "difference",
        "temporal",
    ]

    OPTICAL_SAR_KEYWORDS = [
        "optical",
        "sar",
        "radar",
        "multisensor",
        "both sensors",
        "cross-modal",
        "cross modal",
        "backscatter",
        "polarization",
        "fusion",
        "vegetation",
        "water",
        "built-up",
        "built up",
        "land cover",
        "land-cover",
        "spectral",
        "indices",
        "ndvi",
        "ndwi",
        "ndbi",
        "sentinel",
    ]

    @classmethod
    def route(cls, context: AnalysisContext) -> RoutingDecision:
        query_lower = context.query.lower()
        num_images = context.image_count

        # Explicit metadata task specification
        explicit_task = context.metadata.get("task")
        if explicit_task in cls.SUPPORTED_TASKS:
            return RoutingDecision(
                task=explicit_task,
                confidence=1.0,
                reason=f"Explicit task requested via metadata: '{explicit_task}'",
                selected_tools=cls.SUPPORTED_TASKS[explicit_task],
            )

        # Rule 1: Two images with explicit Optical + SAR / Radar / Fusion keywords or cross-modal pair detection
        has_optical_sar_kw = any(kw in query_lower for kw in cls.OPTICAL_SAR_KEYWORDS)
        has_change_kw = any(kw in query_lower for kw in cls.CHANGE_KEYWORDS)

        if num_images == 2 and (has_optical_sar_kw or context.cross_modal_pair) and not has_change_kw:
            return RoutingDecision(
                task="optical_sar",
                confidence=0.95,
                reason="Query requests multimodal Optical and SAR fusion analysis on 2 sensor images.",
                selected_tools=cls.SUPPORTED_TASKS["optical_sar"],
            )

        # Rule 2: Two images with temporal change-related keywords (Change analysis priority for temporal change queries)
        if num_images == 2 and has_change_kw:
            return RoutingDecision(
                task="change_analysis",
                confidence=0.96,
                reason="Query contains temporal change keywords with 2 comparison images.",
                selected_tools=cls.SUPPORTED_TASKS["change_analysis"],
            )

        # Rule 3: Two images with Optical/SAR keywords even if general words present
        if num_images == 2 and (has_optical_sar_kw or context.cross_modal_pair):
            return RoutingDecision(
                task="optical_sar",
                confidence=0.92,
                reason="Query specifies Optical/SAR sensor analysis on image pair.",
                selected_tools=cls.SUPPORTED_TASKS["optical_sar"],
            )

        # Rule 4: Single image visual question answering (VQA)
        if num_images == 1:
            return RoutingDecision(
                task="vqa",
                confidence=0.95,
                reason="Single satellite image with a visual query.",
                selected_tools=cls.SUPPORTED_TASKS["vqa"],
            )

        # Fallback for 2 images if no specific keywords matched: default to change_analysis
        if num_images == 2:
            return RoutingDecision(
                task="change_analysis",
                confidence=0.80,
                reason="Bi-temporal pair provided without explicit keywords; defaulting to change analysis workflow.",
                selected_tools=cls.SUPPORTED_TASKS["change_analysis"],
            )

        # Fallback for general queries
        return RoutingDecision(
            task="vqa",
            confidence=0.70,
            reason="Defaulting to remote sensing visual question answering.",
            selected_tools=cls.SUPPORTED_TASKS["vqa"],
        )
