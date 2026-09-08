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
    ]

    @classmethod
    def route(cls, context: AnalysisContext) -> RoutingDecision:
        query_lower = context.query.lower()
        num_images = context.image_count

        # Rule 1: Two images with temporal change-related keywords (Change analysis takes priority)
        if num_images == 2 and any(kw in query_lower for kw in cls.CHANGE_KEYWORDS):
            return RoutingDecision(
                task="change_analysis",
                confidence=0.96,
                reason="Query contains temporal change keywords with 2 comparison images.",
                selected_tools=cls.SUPPORTED_TASKS["change_analysis"],
            )

        # Rule 2: Two images with Optical + SAR / Radar keywords
        if num_images == 2 and any(kw in query_lower for kw in cls.OPTICAL_SAR_KEYWORDS):
            return RoutingDecision(
                task="optical_sar",
                confidence=0.94,
                reason="Query requests multimodal Optical and SAR fusion analysis on 2 sensor images.",
                selected_tools=cls.SUPPORTED_TASKS["optical_sar"],
            )

        # Rule 3: Single image visual question answering (VQA)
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
