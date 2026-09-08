import time
from typing import List
from app.tools.base import BaseTool, ToolResult
from app.agent.context import AnalysisContext
from app.tools.optical_sar.mock_model import MockOpticalSARModel
from app.tools.common.evidence import format_evidence


class OpticalSARTool(BaseTool):
    name: str = "optical_sar_tool"
    description: str = "Specialist tool for fused cross-modal analysis of co-registered Optical + SAR satellite imagery."
    supported_tasks: List[str] = ["optical_sar"]

    def __init__(self):
        self.engine = MockOpticalSARModel()

    def can_handle(self, context: AnalysisContext) -> bool:
        return context.image_count == 2

    async def run(self, context: AnalysisContext) -> ToolResult:
        start = time.perf_counter()
        optical_path = context.image_paths[0] if len(context.image_paths) > 0 else ""
        sar_path = context.image_paths[1] if len(context.image_paths) > 1 else ""

        result = self.engine.analyze_fusion(query=context.query, optical_path=optical_path, sar_path=sar_path)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        evidence = format_evidence(
            visual_artifacts=[optical_path, sar_path] if (optical_path and sar_path) else [],
            metrics=result.get("fusion_metrics", {}),
            key_observations=result.get("observations", [])
        )

        return ToolResult(
            tool=self.name,
            status="success",
            answer=result.get("answer", ""),
            confidence=result.get("confidence", 0.95),
            evidence=evidence,
            structured_output={
                "task": "optical_sar",
                "fusion_metrics": result.get("fusion_metrics", {}),
                "observations": result.get("observations", []),
                "elapsed_ms": round(elapsed_ms, 2)
            },
            metadata={
                "sensor_pair": ["OPTICAL", "SAR"],
                "paths": [optical_path, sar_path],
                "cross_modal_pair": context.cross_modal_pair,
            },
            models=["crossmodal-sar-opt-fusion-v1"]
        )
