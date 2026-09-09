import time
from typing import List, Dict, Any, Optional
from app.agent.context import AnalysisContext
from app.agent.trace import ExecutionTrace
from app.agent.validator import InputValidator
from app.agent.router import QueryRouter
from app.agent.registry import tool_registry, ToolRegistry
from app.agent.aggregator import EvidenceAggregator
from app.core.exceptions import ValidationError, ToolExecutionError
from app.core.logging import logger


class Controller:
    """
    SatQuery AI Central Agent Controller.
    Orchestrates the lightweight pipeline:
    validate -> create context -> route query -> select tool -> execute tool -> aggregate result -> return response.
    """

    def __init__(self, registry: Optional[ToolRegistry] = None):
        self.validator = InputValidator()
        self.router = QueryRouter()
        self.registry = registry or tool_registry
        self.aggregator = EvidenceAggregator()

    async def run(
        self,
        query: str,
        image_paths: Optional[List[str]] = None,
        request_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        configuration: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        pipeline_start = time.perf_counter()
        req_id = request_id or session_id or f"req-{int(time.time() * 1000)}"
        trace = ExecutionTrace(session_id=req_id)
        paths = image_paths or []

        # 1. Validate
        step_start = time.perf_counter()
        is_valid, errors = self.validator.validate(query, paths)
        step_elapsed = (time.perf_counter() - step_start) * 1000.0

        if not is_valid:
            trace.add_step(
                component="input_validator",
                status="failed",
                message=f"Validation failed: {'; '.join(errors)}",
                metadata={"errors": errors, "query": query, "image_count": len(paths)},
                elapsed_time_ms=step_elapsed,
            )
            trace.total_duration_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
            raise ValidationError(f"Validation failed: {', '.join(errors)}", {"errors": errors})

        trace.add_step(
            component="input_validator",
            status="success",
            message="Input query and image paths successfully validated",
            metadata={"query_length": len(query), "image_count": len(paths)},
            elapsed_time_ms=step_elapsed,
        )

        # 2. Create Context
        step_start = time.perf_counter()
        context = AnalysisContext.create(
            query=query,
            image_paths=paths,
            request_id=req_id,
            metadata=metadata,
            configuration=configuration,
        )
        step_elapsed = (time.perf_counter() - step_start) * 1000.0
        trace.add_step(
            component="context_builder",
            status="success",
            message="AnalysisContext initialized with geospatial metadata and modality detection",
            metadata={
                "request_id": context.request_id,
                "modalities": context.modalities,
                "temporal_pair": context.temporal_pair,
                "cross_modal_pair": context.cross_modal_pair,
            },
            elapsed_time_ms=step_elapsed,
        )

        # 3. Route Query
        step_start = time.perf_counter()
        routing_decision = self.router.route(context)
        step_elapsed = (time.perf_counter() - step_start) * 1000.0
        trace.add_step(
            component="query_router",
            status="success",
            message=f"Query classified as {routing_decision.task}",
            metadata={
                "task": routing_decision.task,
                "confidence": routing_decision.confidence,
                "reason": routing_decision.reason,
                "selected_tools": routing_decision.selected_tools,
            },
            elapsed_time_ms=step_elapsed,
        )

        # 4. Select Tool
        step_start = time.perf_counter()
        tool = self.registry.get(routing_decision.task)
        step_elapsed = (time.perf_counter() - step_start) * 1000.0

        if not tool:
            trace.add_step(
                component="tool_registry",
                status="failed",
                message=f"No specialist tool registered for task '{routing_decision.task}'",
                metadata={"task": routing_decision.task},
                elapsed_time_ms=step_elapsed,
            )
            trace.total_duration_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
            raise ToolExecutionError(f"No tool registered for task '{routing_decision.task}'")

        trace.add_step(
            component="tool_registry",
            status="success",
            message=f"Selected tool '{tool.name}' for task '{routing_decision.task}'",
            metadata={"tool_name": tool.name, "supported_tasks": tool.supported_tasks},
            elapsed_time_ms=step_elapsed,
        )

        # 5. Execute Tool
        step_start = time.perf_counter()
        try:
            tool_result = await tool.run(context)
            step_elapsed = (time.perf_counter() - step_start) * 1000.0
            trace.add_step(
                component="tool_execution",
                status="success",
                message=f"Specialist tool '{tool.name}' executed successfully",
                metadata={
                    "tool": tool.name,
                    "confidence": tool_result.confidence,
                    "status": tool_result.status,
                    "models": tool_result.models,
                },
                elapsed_time_ms=step_elapsed,
            )
        except Exception as e:
            step_elapsed = (time.perf_counter() - step_start) * 1000.0
            trace.add_step(
                component="tool_execution",
                status="failed",
                message=f"Execution error in tool '{tool.name}': {str(e)}",
                metadata={"tool": tool.name, "error": str(e)},
                elapsed_time_ms=step_elapsed,
            )
            trace.total_duration_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
            raise ToolExecutionError(f"Specialist tool '{tool.name}' failed: {str(e)}")

        # 6. Aggregate Result
        step_start = time.perf_counter()
        trace.total_duration_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 2)
        response_payload = self.aggregator.aggregate(
            context=context,
            tool_result=tool_result,
            routing_decision=routing_decision,
            trace=trace,
        )
        step_elapsed = (time.perf_counter() - step_start) * 1000.0
        trace.add_step(
            component="evidence_aggregator",
            status="success",
            message="Synthesized grounded answer, metrics, and execution trace into final payload",
            metadata={"total_steps": len(trace.steps)},
            elapsed_time_ms=step_elapsed,
        )

        # Update final trace in payload
        response_payload["execution_trace"] = trace.model_dump()
        return response_payload


# Aliases and singleton
AgentController = Controller
Orchestrator = Controller
controller = Controller()
orchestrator = controller
