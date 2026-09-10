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
                "answer": "A valid image path and non-empty question are required.",
                "error": {
                    "code": "VQA_INVALID_INPUT",
                    "message": "A valid image path and non-empty question are required.",
                },
            }
            if context is not None:
                return ToolResult(
                    tool=self.name,
                    status="error",
                    answer="A valid image path and non-empty question are required.",
                    confidence=None,
                    structured_output=err_dict,
                    metadata={"error": err_dict["error"]},
                )
            return err_dict

        # Validate question presence and type
        if not question or not isinstance(question, str) or not question.strip():
            err_dict = {
                "tool": self.name,
                "status": "error",
                "answer": "A valid image path and non-empty question are required.",
                "error": {
                    "code": "VQA_INVALID_INPUT",
                    "message": "A valid image path and non-empty question are required.",
                },
            }
            if context is not None:
                return ToolResult(
                    tool=self.name,
                    status="error",
                    answer="A valid image path and non-empty question are required.",
                    confidence=None,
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
                "answer": f"Image file not found or inaccessible at path: '{cleaned_image_path}'.",
                "error": {
                    "code": "VQA_IMAGE_NOT_FOUND",
                    "message": f"Image file not found or inaccessible at path: '{cleaned_image_path}'.",
                },
            }
            if context is not None:
                return ToolResult(
                    tool=self.name,
                    status="error",
                    answer=f"Image file not found or inaccessible at path: '{cleaned_image_path}'.",
                    confidence=None,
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
                "answer": f"VQA Execution Failed: {message}",
                "error": {
                    "code": code,
                    "message": message,
                },
            }
            if context is not None:
                return ToolResult(
                    tool=self.name,
                    status="error",
                    answer=f"VQA Execution Failed: {message}",
                    confidence=None,
                    structured_output=err_dict,
                    metadata={"error": err_dict["error"]},
                )
            return err_dict

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # Extract model outputs
        answer_text = model_response.get("answer", "")
        raw_confidence = model_response.get("confidence")
        confidence = float(raw_confidence) if raw_confidence is not None else None
        evidence = model_response.get("evidence", [])
        model_meta = model_response.get("metadata", {})

        metadata = dict(model_meta)
        mode = metadata.get("mode", "real" if confidence is None else "mock")
        metadata.setdefault("mode", mode)
        metadata.setdefault("confidence_type", "not_provided" if confidence is None else "heuristic")

        model_name = metadata.get("model_name") or metadata.get("model") or "paligemma-3b-ft-rsvqa"

        if context is not None:
            return ToolResult(
                tool=self.name,
                status="success",
                answer=answer_text,
                confidence=confidence,
                evidence={"key_observations": evidence},
                structured_output={
                    "question": cleaned_question,
                    "image_path": cleaned_image_path,
                    "answer": answer_text,
                    "mode": mode,
                    "model_name": model_name,
                    "confidence_type": metadata.get("confidence_type"),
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
                "mode": mode,
                "model_name": model_name,
                "confidence_type": metadata.get("confidence_type"),
                "elapsed_ms": round(elapsed_ms, 2),
            },
            "metadata": metadata,
            "models": [model_name],
        }
