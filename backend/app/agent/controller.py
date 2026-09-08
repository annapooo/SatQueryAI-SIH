import time
from typing import List, Dict, Any, Optional
from app.agent.context import AnalysisContext
from app.agent.trace import ExecutionTrace
from app.agent.validator import InputValidator
from app.agent.router import QueryRouter
from app.agent.registry import tool_registry
from app.agent.aggregator import EvidenceAggregator
from app.core.exceptions import ValidationError, ToolExecutionError
from app.core.logging import logger


class Orchestrator:
    """
    SatQuery AI Central Orchestrator Agent.
    Coordinates input validation, workflow routing, tool execution, and evidence aggregation.
    """

    def __init__(self):
        self.validator = InputValidator()
        self.router = QueryRouter()
        self.registry = tool_registry
        self.aggregator = EvidenceAggregator()

    async def run(self, query: str, image_paths: List[str], session_id: Optional[str] = None) -> Dict[str, Any]:
        start_time = time.perf_counter()
        context = AnalysisContext(
            query=query,
            image_paths=image_paths,
            session_id=session_id or f"sq-{int(time.time()*1000)}"
        )
        trace = ExecutionTrace(session_id=context.session_id)

        # Step 1: Input Validation
        step1_start = time.perf_counter()
        is_valid, validation_errors = self.validator.validate(query, image_paths)
        step1_dur = (time.perf_counter() - step1_start) * 1000.0

        if not is_valid:
            trace.add_step(
                name="Input Validation",
                details={"errors": validation_errors},
                duration_ms=step1_dur,
                status="FAILED"
            )
            trace.total_duration_ms = (time.perf_counter() - start_time) * 1000.0
            raise ValidationError(f"Validation failed: {', '.join(validation_errors)}", {"errors": validation_errors})

        trace.add_step(
            name="Input Validation",
            details={"image_count": len(image_paths), "query_length": len(query)},
            duration_ms=step1_dur,
            status="SUCCESS"
        )

        # Step 2: Query Routing
        step2_start = time.perf_counter()
        tool_name, route_conf, rationale = self.router.route(query, image_paths)
        context.routed_tool_name = tool_name
        step2_dur = (time.perf_counter() - step2_start) * 1000.0

        trace.add_step(
            name="Query Routing",
            details={"selected_tool": tool_name, "route_confidence": route_conf, "rationale": rationale},
            duration_ms=step2_dur,
            status="SUCCESS"
        )

        # Step 3: Tool Execution
        tool = self.registry.get(tool_name)
        if not tool:
            raise ToolExecutionError(f"Selected tool '{tool_name}' not found in registry.")

        step3_start = time.perf_counter()
        tool_result = await tool.execute(query=query, image_paths=image_paths)
        step3_dur = (time.perf_counter() - step3_start) * 1000.0

        trace.add_step(
            name=f"Specialist Tool Execution ({tool.name})",
            details={
                "tool_name": tool.name,
                "status": tool_result.status,
                "confidence": tool_result.confidence
            },
            duration_ms=step3_dur,
            status=tool_result.status
        )

        # Step 4: Evidence Aggregation
        step4_start = time.perf_counter()
        trace.total_duration_ms = (time.perf_counter() - start_time) * 1000.0
        response_payload = self.aggregator.aggregate(context, tool_result, trace)
        step4_dur = (time.perf_counter() - step4_start) * 1000.0

        trace.add_step(
            name="Evidence Aggregation",
            details={"artifacts_count": len(tool_result.evidence.get("visual_artifacts", []))},
            duration_ms=step4_dur,
            status="SUCCESS"
        )

        response_payload["execution_trace"] = trace.model_dump()
        return response_payload


orchestrator = Orchestrator()
