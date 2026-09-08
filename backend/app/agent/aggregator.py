from typing import Dict, Any
from app.tools.base import ToolResult
from app.agent.trace import ExecutionTrace
from app.agent.context import AnalysisContext


class EvidenceAggregator:
    """Aggregates tool outputs, intermediate metrics, and traces into final response format."""

    @staticmethod
    def aggregate(
        context: AnalysisContext,
        tool_result: ToolResult,
        trace: ExecutionTrace
    ) -> Dict[str, Any]:
        return {
            "session_id": context.session_id,
            "query": context.query,
            "routed_tool": context.routed_tool_name,
            "answer": tool_result.answer,
            "confidence": tool_result.confidence,
            "evidence": tool_result.evidence,
            "execution_trace": trace.model_dump(),
            "metadata": {
                **context.metadata,
                **tool_result.metadata,
                "total_duration_ms": trace.total_duration_ms
            }
        }
