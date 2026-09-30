from typing import Dict, Any, Optional
from app.tools.base import ToolResult
from app.agent.trace import ExecutionTrace
from app.agent.context import AnalysisContext
from app.agent.router import RoutingDecision


class EvidenceAggregator:
    """
    Evidence Aggregator synthesizes the AnalysisContext, ToolResult, RoutingDecision,
    and ExecutionTrace into a final standardized response payload with transparent Agent Decision exposure.
    """

    @staticmethod
    def aggregate(
        context: AnalysisContext,
        tool_result: ToolResult,
        routing_decision: RoutingDecision,
        trace: ExecutionTrace,
    ) -> Dict[str, Any]:
        intent_map = {
            "vqa": "Visual Question Answering",
            "optical_sar": "Optical + SAR Analysis",
            "change_analysis": "Bi-Temporal Change Detection",
            "captioning": "Scene Captioning",
            "grounding": "Visual Grounding",
        }
        detected_intent = intent_map.get(routing_decision.task, routing_decision.task.replace("_", " ").title())

        tool_name_map = {
            "rsvqa_tool": "RSVQA Tool",
            "optical_sar_tool": "OpticalSAR Tool",
            "change_detection": "Change Detection Tool",
            "unsupported_capability_tool": "Unsupported Capability Notice",
        }
        selected_tool_display = tool_name_map.get(tool_result.tool, tool_result.tool)

        if context.image_count == 1:
            inputs_display = "1 image"
        elif routing_decision.task == "optical_sar" or context.cross_modal_pair:
            inputs_display = "Optical + SAR"
        else:
            inputs_display = "T1 + T2 (Temporal Pair)"

        models_used = tool_result.models or (
            ["SmolVLM-256M-Instruct"] if routing_decision.task == "vqa"
            else (["OpticalSAR-Fusion"] if routing_decision.task == "optical_sar"
            else (["BiTemporal-Differencing"] if routing_decision.task == "change_analysis" else []))
        )
        primary_model = models_used[0] if models_used else "Agent Orchestrator"

        agent_decision = {
            "detected_intent": detected_intent,
            "inputs": inputs_display,
            "selected_tool": selected_tool_display,
            "tool_id": tool_result.tool,
            "model": primary_model,
            "models": models_used,
            "reason": routing_decision.reason,
            "confidence": routing_decision.confidence,
        }

        boxes = tool_result.structured_output.get("boxes", []) if isinstance(tool_result.structured_output, dict) else []
        return {
            "request_id": context.request_id,
            "session_id": context.request_id,
            "query": context.query,
            "task": routing_decision.task,
            "routed_tool": tool_result.tool,
            "routing_decision": routing_decision.model_dump(),
            "agent_decision": agent_decision,
            "answer": tool_result.answer,
            "confidence": tool_result.confidence,
            "evidence": tool_result.evidence,
            "structured_output": tool_result.structured_output,
            "boxes": boxes,
            "execution_trace": trace.model_dump(),
            "metadata": {
                **context.metadata,
                **tool_result.metadata,
                "image_count": context.image_count,
                "modalities": context.modalities,
                "temporal_pair": context.temporal_pair,
                "cross_modal_pair": context.cross_modal_pair,
                "models": models_used,
                "total_duration_ms": trace.total_duration_ms,
            },
        }
