import time
from typing import List
from app.tools.base import BaseTool, ToolResult
from app.agent.context import AnalysisContext
from app.tools.change_detection.detector import ChangeDetector
from app.tools.change_detection.visualization import generate_change_mask_metadata
from app.tools.common.evidence import format_evidence


class ChangeDetectionTool(BaseTool):
    name: str = "change_detection"
    description: str = "Specialist tool for bi-temporal remote sensing change detection between two timestamps."
    supported_tasks: List[str] = ["change_analysis", "change_detection"]

    def __init__(self):
        self.detector = ChangeDetector()

    def can_handle(self, context: AnalysisContext) -> bool:
        return context.image_count == 2

    async def run(self, context: AnalysisContext) -> ToolResult:
        start = time.perf_counter()
        img_t1 = context.image_paths[0] if len(context.image_paths) > 0 else ""
        img_t2 = context.image_paths[1] if len(context.image_paths) > 1 else ""

        configuration = context.configuration or {}
        if "change_detection_threshold" in configuration:
            self.detector.threshold = float(configuration["change_detection_threshold"])
        configured_output_dir = context.output_dir or configuration.get("output_dir")
        if configured_output_dir:
            from pathlib import Path
            self.detector.output_dir = Path(configured_output_dir)

        result = self.detector.predict(query=context.query, img_t1=img_t1, img_t2=img_t2)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        viz_meta = generate_change_mask_metadata(
            result.get("metrics", {}),
            mask_path=result.get("change_mask"),
        )
        evidence = format_evidence(
            visual_artifacts=[img_t1, img_t2] if (img_t1 and img_t2) else [],
            metrics=result.get("metrics", {}),
            key_observations=result.get("observations", [])
        )
        evidence["visualization"] = viz_meta

        return ToolResult(
            tool=self.name,
            status="success",
            answer=result.get("answer", ""),
            confidence=result["confidence"],
            evidence=evidence,
            structured_output={
                "task": "change_analysis",
                "metrics": result.get("metrics", {}),
                "observations": result.get("observations", []),
                "change_mask": result.get("change_mask"),
                "elapsed_ms": round(elapsed_ms, 2)
            },
            metadata={
                "image_pair": [img_t1, img_t2],
                "temporal_pair": context.temporal_pair,
                "acquisition_dates": context.acquisition_dates or [],
            },
            models=["classical-pixel-difference"]
        )
