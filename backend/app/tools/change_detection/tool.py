import time
from typing import List
from app.tools.base import BaseSpecialistTool, ToolResult
from app.tools.change_detection.detector import ChangeDetector
from app.tools.change_detection.visualization import generate_change_mask_metadata
from app.tools.common.evidence import format_evidence


class ChangeDetectionTool(BaseSpecialistTool):
    name: str = "change_detection_tool"
    description: str = "Specialist tool for bi-temporal remote sensing change detection between two timestamps."
    required_images: int = 2

    def __init__(self):
        self.detector = ChangeDetector()

    async def execute(self, query: str, image_paths: List[str], **kwargs) -> ToolResult:
        start = time.perf_counter()
        img_t1 = image_paths[0] if len(image_paths) > 0 else ""
        img_t2 = image_paths[1] if len(image_paths) > 1 else ""

        result = self.detector.predict(query=query, img_t1=img_t1, img_t2=img_t2)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        viz_meta = generate_change_mask_metadata(result.get("metrics", {}))
        evidence = format_evidence(
            visual_artifacts=[img_t1, img_t2],
            metrics=result.get("metrics", {}),
            key_observations=result.get("observations", [])
        )
        evidence["visualization"] = viz_meta

        return ToolResult(
            tool_name=self.name,
            status="SUCCESS",
            answer=result.get("answer", ""),
            confidence=result.get("confidence", 0.93),
            evidence=evidence,
            metadata={"image_pair": [img_t1, img_t2]},
            execution_time_ms=round(elapsed_ms, 2)
        )
