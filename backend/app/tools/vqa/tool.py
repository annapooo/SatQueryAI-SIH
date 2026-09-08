import time
from typing import List
from app.tools.base import BaseTool, ToolResult
from app.agent.context import AnalysisContext
from app.tools.vqa.model_adapter import VQAModelAdapter
from app.tools.common.evidence import format_evidence


class VQATool(BaseTool):
    name: str = "rsvqa_tool"
    description: str = "Specialist tool for visual question answering on single remote sensing optical imagery."
    supported_tasks: List[str] = ["vqa"]

    def __init__(self):
        self.adapter = VQAModelAdapter()

    def can_handle(self, context: AnalysisContext) -> bool:
        return context.image_count >= 1

    async def run(self, context: AnalysisContext) -> ToolResult:
        start = time.perf_counter()
        img_path = context.image_paths[0] if context.image_paths else ""
        
        result = self.adapter.predict(query=context.query, image_path=img_path)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        evidence = format_evidence(
            visual_artifacts=[img_path] if img_path else [],
            key_observations=result.get("observations", []),
            metrics={"confidence_score": result.get("confidence", 0.90)},
        )

        return ToolResult(
            tool=self.name,
            status="success",
            answer=result.get("answer", ""),
            confidence=result.get("confidence", 0.90),
            evidence=evidence,
            structured_output={
                "task": "vqa",
                "observations": result.get("observations", []),
                "elapsed_ms": round(elapsed_ms, 2)
            },
            metadata={
                "image_count": context.image_count,
                "input_path": img_path,
                "modalities": context.modalities,
            },
            models=["rsvqa-base-v1"]
        )
