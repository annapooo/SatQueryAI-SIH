import os
import time
from typing import Any, Dict, List, Optional, Union
from app.agent.context import AnalysisContext
from app.tools.base import BaseTool, ToolResult
from app.tools.vqa.model_adapter import VQAModelAdapter
from app.tools.vqa.grounding import classify_spatial_query, GroundingEngine
from app.tools.common.evidence import format_evidence
from app.core.logging import logger


class VQATool(BaseTool):
    """VQA Tool wrapper for executing Remote Sensing Visual Question Answering."""

    name: str = "rsvqa_tool"
    description: str = "Specialist tool for visual question answering on single remote sensing optical imagery."
    supported_tasks: List[str] = ["vqa", "rsvqa_tool", "remote_sensing_vqa"]

    def __init__(self, model: Optional[VQAModelAdapter] = None) -> None:
        """Initialize VQATool with optional model adapter injection."""
        self.adapter = model or VQAModelAdapter()

    def can_handle(self, context: AnalysisContext) -> bool:
        """Check whether this tool can handle the given analysis context."""
        return context.image_count >= 1

    async def run(self, context: AnalysisContext) -> ToolResult:
        start_pipeline = time.perf_counter()
        img_path = context.image_paths[0] if context.image_paths else ""

        # 1. Run PaliGemma VQA
        try:
            result = self.adapter.predict(query=context.query, image_path=img_path)
            model_meta = result.get("metadata", {})
            vqa_ms = model_meta.get("inference_time_ms", 0.0)
            vqa_answer = result.get("answer", "")
        except RuntimeError as rt_err:
            logger.error(f"[VQA] Runtime error: {rt_err}")
            print(f"[VQA] Runtime error: {rt_err}", flush=True)
            result = {"answer": str(rt_err), "confidence": 0.0, "observations": [str(rt_err)]}
            model_meta = {"model": "google/paligemma2-3b-pt-224", "device": "unavailable", "error": str(rt_err)}
            vqa_ms = 0.0
            vqa_answer = str(rt_err)
        except Exception as vqa_err:
            logger.error(f"[VQA] Prediction error: {vqa_err}")
            print(f"[VQA] Prediction error: {vqa_err}", flush=True)
            result = {"answer": f"VQA Error: {str(vqa_err)}", "confidence": 0.0, "observations": [str(vqa_err)]}
            model_meta = {"model": "google/paligemma2-3b-pt-224", "device": "error", "error": str(vqa_err)}
            vqa_ms = 0.0
            vqa_answer = f"VQA Error: {str(vqa_err)}"

        logger.info(f"[VQA] question={context.query}")
        logger.info(f"[VQA] answer={vqa_answer}")
        logger.info(f"[VQA] inference_time_ms={vqa_ms}")
        print(f"[VQA] question={context.query}", flush=True)
        print(f"[VQA] answer={vqa_answer}", flush=True)
        print(f"[VQA] inference_time_ms={vqa_ms}", flush=True)

        # 2. Run Grounding if Spatial Query
        is_spatial, target_entity = classify_spatial_query(context.query)
        boxes = []
        grounding_ms = 0.0
        g_model = "none"

        if is_spatial and img_path:
            try:
                boxes, grounding_ms, g_model = GroundingEngine.detect(img_path, target_entity)
            except Exception as g_err:
                logger.warning(f"Grounding execution failed: {g_err}")
                boxes = []
                grounding_ms = 0.0
                g_model = "failed"

            logger.info(f"[GROUNDING] model={g_model}")
            logger.info(f"[GROUNDING] detections={len(boxes)}")
            logger.info(f"[GROUNDING] boxes={boxes}")
            logger.info(f"[GROUNDING] inference_time_ms={grounding_ms}")
            print(f"[GROUNDING] model={g_model}", flush=True)
            print(f"[GROUNDING] detections={len(boxes)}", flush=True)
            print(f"[GROUNDING] boxes={boxes}", flush=True)
            print(f"[GROUNDING] inference_time_ms={grounding_ms}", flush=True)
        else:
            logger.info(f"[GROUNDING] model=none")
            logger.info(f"[GROUNDING] detections=0")
            logger.info(f"[GROUNDING] boxes=[] (Non-spatial or general query)")
            logger.info(f"[GROUNDING] inference_time_ms=0.0")
            print(f"[GROUNDING] model=none", flush=True)
            print(f"[GROUNDING] detections=0", flush=True)
            print(f"[GROUNDING] boxes=[] (Non-spatial or general query)", flush=True)
            print(f"[GROUNDING] inference_time_ms=0.0", flush=True)

        total_ms = round((time.perf_counter() - start_pipeline) * 1000.0, 2)

        evidence = format_evidence(
            visual_artifacts=[img_path] if img_path else [],
            key_observations=result.get("observations", []),
            metrics={"confidence_score": result.get("confidence", 0.95)},
        )

        return ToolResult(
            tool=self.name,
            status="success",
            answer=result.get("answer", ""),
            confidence=result.get("confidence", 0.95),
            evidence=evidence,
            structured_output={
                "task": "vqa",
                "observations": result.get("observations", []),
                "boxes": boxes,
                "vqa_inference_time_ms": vqa_ms,
                "grounding_inference_time_ms": grounding_ms,
                "total_inference_time_ms": total_ms,
                "model_metadata": model_meta,
            },
            metadata={
                "image_count": context.image_count,
                "input_path": img_path,
                "modalities": context.modalities,
                "model": model_meta.get("model", "google/paligemma2-3b-pt-224"),
                "device": model_meta.get("device", "cuda"),
                "quantization": model_meta.get("quantization", "4-bit NF4"),
                "vqa_inference_time_ms": vqa_ms,
                "grounding_inference_time_ms": grounding_ms,
                "total_inference_time_ms": total_ms,
                "question": context.query,
                "answer": result.get("answer", ""),
                "boxes": boxes,
            },
            models=["google/paligemma2-3b-pt-224"]
        )
