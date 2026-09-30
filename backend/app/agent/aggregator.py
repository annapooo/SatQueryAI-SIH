from typing import Dict, Any, Optional
from app.tools.base import ToolResult
from app.agent.trace import ExecutionTrace
from app.agent.context import AnalysisContext
from app.agent.router import RoutingDecision


class EvidenceAggregator:
    """
    Evidence Aggregator synthesizes the AnalysisContext, ToolResult, RoutingDecision,
    and ExecutionTrace into a final standardized response payload.
    """

    @staticmethod
    def aggregate(
        context: AnalysisContext,
        tool_result: ToolResult,
        routing_decision: RoutingDecision,
        trace: ExecutionTrace,
    ) -> Dict[str, Any]:
        boxes = tool_result.structured_output.get("boxes", []) if isinstance(tool_result.structured_output, dict) else []
        return {
            "request_id": context.request_id,
            "session_id": context.request_id,
            "query": context.query,
            "task": routing_decision.task,
            "routed_tool": tool_result.tool,
            "routing_decision": routing_decision.model_dump(),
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
                "models": tool_result.models,
                "total_duration_ms": trace.total_duration_ms,
            },
        }
