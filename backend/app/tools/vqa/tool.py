import time
from typing import List
from app.tools.base import BaseSpecialistTool, ToolResult
from app.tools.vqa.model_adapter import VQAModelAdapter
from app.tools.common.evidence import format_evidence


class VQATool(BaseSpecialistTool):
    name: str = "rsvqa_tool"
    description: str = "Specialist tool for visual question answering on single remote sensing optical imagery."
    required_images: int = 1

    def __init__(self):
        self.adapter = VQAModelAdapter()

    async def execute(self, query: str, image_paths: List[str], **kwargs) -> ToolResult:
        start = time.perf_counter()
        image_path = image_paths[0] if image_paths else ""
        
        result = self.adapter.predict(query=query, image_path=image_path)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        evidence = format_evidence(
            visual_artifacts=[image_path],
            key_observations=result.get("observations", []),
            metrics={"confidence_score": result.get("confidence", 0.90)}
        )

        return ToolResult(
            tool_name=self.name,
            status="SUCCESS",
            answer=result.get("answer", ""),
            confidence=result.get("confidence", 0.90),
            evidence=evidence,
            metadata={"image_count": len(image_paths), "input_path": image_path},
            execution_time_ms=round(elapsed_ms, 2)
        )
