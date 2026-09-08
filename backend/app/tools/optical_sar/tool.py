import time
from typing import List
from app.tools.base import BaseSpecialistTool, ToolResult
from app.tools.optical_sar.mock_model import MockOpticalSARModel
from app.tools.common.evidence import format_evidence


class OpticalSARTool(BaseSpecialistTool):
    name: str = "optical_sar_tool"
    description: str = "Specialist tool for fused cross-modal analysis of co-registered Optical + SAR satellite imagery."
    required_images: int = 2

    def __init__(self):
        self.engine = MockOpticalSARModel()

    async def execute(self, query: str, image_paths: List[str], **kwargs) -> ToolResult:
        start = time.perf_counter()
        optical_path = image_paths[0] if len(image_paths) > 0 else ""
        sar_path = image_paths[1] if len(image_paths) > 1 else ""

        result = self.engine.analyze_fusion(query=query, optical_path=optical_path, sar_path=sar_path)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        evidence = format_evidence(
            visual_artifacts=[optical_path, sar_path],
            metrics=result.get("fusion_metrics", {}),
            key_observations=result.get("observations", [])
        )

        return ToolResult(
            tool_name=self.name,
            status="SUCCESS",
            answer=result.get("answer", ""),
            confidence=result.get("confidence", 0.95),
            evidence=evidence,
            metadata={"sensor_pair": ["OPTICAL", "SAR"], "paths": [optical_path, sar_path]},
            execution_time_ms=round(elapsed_ms, 2)
        )
