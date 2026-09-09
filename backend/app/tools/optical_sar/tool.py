import time
from typing import List, Optional
from app.tools.base import BaseTool, ToolResult
from app.agent.context import AnalysisContext
from app.tools.optical_sar.mock_model import BaselineHeuristicOpticalSARModel, OpticalSARModelAdapter
from app.tools.common.evidence import format_evidence


class OpticalSARTool(BaseTool):
    """
    Specialist Tool for Multimodal Cross-Modal Optical + SAR Satellite Analysis.
    Performs joint spectral index evaluation, polarimetric radar decomposition,
    and rule-based heuristic spatial fusion.
    """
    name: str = "optical_sar_tool"
    description: str = "Specialist tool for fused cross-modal analysis of co-registered Optical + SAR satellite imagery."
    supported_tasks: List[str] = ["optical_sar", "optical_sar_fusion"]

    def __init__(self, adapter: Optional[OpticalSARModelAdapter] = None):
        self.adapter = adapter or BaselineHeuristicOpticalSARModel()

    def can_handle(self, context: AnalysisContext) -> bool:
        return context.image_count == 2

    async def run(self, context: AnalysisContext) -> ToolResult:
        start = time.perf_counter()
        optical_path = context.image_paths[0] if len(context.image_paths) > 0 else ""
        sar_path = context.image_paths[1] if len(context.image_paths) > 1 else ""

        result = self.adapter.predict(
            query=context.query,
            optical_path=optical_path,
            sar_path=sar_path,
            output_dir=context.output_dir,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        visual_artifacts = result.get("visual_artifacts", [])
        if not visual_artifacts and optical_path and sar_path:
            visual_artifacts = [optical_path, sar_path]

        evidence = format_evidence(
            visual_artifacts=visual_artifacts,
            metrics=result.get("fusion_metrics", {}),
            key_observations=result.get("observations", []),
        )

        return ToolResult(
            tool=self.name,
            status=result.get("status", "success"),
            answer=result.get("answer", ""),
            confidence=result.get("confidence", 0.85),
            evidence=evidence,
            structured_output={
                "task": "optical_sar",
                "measured_features": result.get("measured_features", {}),
                "heuristic_inference": result.get("heuristic_inference", {}),
                "regions": result.get("regions", []),
                "fusion_metrics": result.get("fusion_metrics", {}),
                "elapsed_ms": round(elapsed_ms, 2),
            },
            metadata={
                "sensor_pair": ["OPTICAL", "SAR"],
                "paths": [optical_path, sar_path],
                "cross_modal_pair": context.cross_modal_pair,
                "acquisition_dates": context.acquisition_dates or [],
            },
            models=["optical-sar-baseline-v1"]
        )
