import os
import time
from typing import Any, Dict, List, Optional, Union
from app.agent.context import AnalysisContext
from app.tools.base import BaseTool, ToolResult
from .model_adapter import RemoteSensingVQAModel, VQAModelAdapter


class VQATool(BaseTool):
    """VQA Tool wrapper for executing Remote Sensing Visual Question Answering."""

    name: str = "rsvqa_tool"
    description: str = "Specialist tool for visual question answering on single remote sensing optical imagery."
    supported_tasks: List[str] = ["vqa", "rsvqa_tool", "remote_sensing_vqa"]

    def __init__(self, model: Optional[RemoteSensingVQAModel] = None) -> None:
        """Initialize VQATool with optional model adapter injection."""
        if model is None:
            model = VQAModelAdapter()
        self.model = model

    def can_handle(self, context: AnalysisContext) -> bool:
        """Check whether this tool can handle the given analysis context."""
        return context.image_count >= 1

    async def run(
        self,
        context: Optional[AnalysisContext] = None,
        image_path: Optional[str] = None,
        question: Optional[str] = None,
    ) -> Union[ToolResult, Dict[str, Any]]:
        """Run VQA analysis on an image using the injected model adapter.

        Supports invocation via AnalysisContext object or direct image_path + question parameters.
        """
        # Extract inputs from context if provided
        if context is not None:
            if not question:
                question = context.query
            if not image_path and context.image_paths:
                image_path = context.image_paths[0]

        # Validate image path presence and type
        if not image_path or not isinstance(image_path, str) or not image_path.strip():
            err_dict = {
                "tool": self.name,
                "status": "error",
                "answer": None,
                "error": {
                    "code": "VQA_INVALID_INPUT",
                    "message": "A valid image path and non-empty question are required.",
                },
            }
            if context is not None:
                return ToolResult(
                    tool=self.name,
                    status="error",
                    answer="",
                    confidence=0.0,
                    structured_output=err_dict,
                    metadata={"error": err_dict["error"]},
                )
            return err_dict

        # Validate question presence and type
        if not question or not isinstance(question, str) or not question.strip():
            err_dict = {
                "tool": self.name,
                "status": "error",
                "answer": None,
                "error": {
                    "code": "VQA_INVALID_INPUT",
                    "message": "A valid image path and non-empty question are required.",
                },
            }
            if context is not None:
                return ToolResult(
                    tool=self.name,
                    status="error",
                    answer="",
                    confidence=0.0,
                    structured_output=err_dict,
                    metadata={"error": err_dict["error"]},
                )
            return err_dict

        cleaned_image_path = image_path.strip()
        cleaned_question = question.strip()

        # Validate image file exists on disk
        if not os.path.exists(cleaned_image_path) or not os.path.isfile(cleaned_image_path):
            err_dict = {
                "tool": self.name,
                "status": "error",
                "answer": None,
                "error": {
                    "code": "VQA_IMAGE_NOT_FOUND",
                    "message": f"Image file not found or inaccessible at path: '{cleaned_image_path}'.",
                },
            }
            if context is not None:
                return ToolResult(
                    tool=self.name,
                    status="error",
                    answer="",
                    confidence=0.0,
                    structured_output=err_dict,
                    metadata={"error": err_dict["error"]},
                )
            return err_dict

        # Execute inference using the injected model adapter
        start = time.perf_counter()
        try:
            model_response = self.model.answer(cleaned_image_path, cleaned_question)
        except Exception as exc:
            err_msg = str(exc)
            code = "VQA_INFERENCE_ERROR"
            message = err_msg
            if err_msg.startswith("[") and "]" in err_msg:
                idx = err_msg.index("]")
                code = err_msg[1:idx].strip()
                message = err_msg[idx + 1 :].strip()

            err_dict = {
                "tool": self.name,
                "status": "error",
                "answer": None,
                "error": {
                    "code": code,
                    "message": message,
                },
            }
            if context is not None:
                return ToolResult(
                    tool=self.name,
                    status="error",
                    answer="",
                    confidence=0.0,
                    structured_output=err_dict,
                    metadata={"error": err_dict["error"]},
                )
            return err_dict

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # Extract model outputs
        answer_text = model_response.get("answer", "")
        confidence = model_response.get("confidence", 0.90)
        evidence = model_response.get("evidence", [])
        model_meta = model_response.get("metadata", {})

        metadata = dict(model_meta)
        metadata.setdefault("confidence_type", "heuristic")

        model_name = metadata.get("model_name") or metadata.get("model") or "unknown_vqa_model"

        if context is not None:
            return ToolResult(
                tool=self.name,
                status="success",
                answer=answer_text,
                confidence=float(confidence) if confidence else 0.90,
                evidence={"key_observations": evidence},
                structured_output={
                    "question": cleaned_question,
                    "image_path": cleaned_image_path,
                    "answer": answer_text,
                    "elapsed_ms": round(elapsed_ms, 2),
                },
                metadata=metadata,
                models=[model_name],
            )

        return {
            "tool": self.name,
            "status": "success",
            "answer": answer_text,
            "confidence": confidence,
            "evidence": evidence,
            "structured_output": {
                "question": cleaned_question,
                "image_path": cleaned_image_path,
                "answer": answer_text,
                "elapsed_ms": round(elapsed_ms, 2),
            },
            "metadata": metadata,
            "models": [model_name],
        }
