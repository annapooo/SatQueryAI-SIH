import time
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class TraceStep(BaseModel):
    step: int
    component: str
    status: str = "success"  # "success" | "failed" | "running"
    message: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    elapsed_time_ms: float = 0.0


class ExecutionTrace(BaseModel):
    """
    Observable audit trace collector recording component-level execution events.
    Exposes only structured execution events without exposing internal chain-of-thought.
    """
    session_id: str
    steps: List[TraceStep] = Field(default_factory=list)
    total_duration_ms: float = 0.0

    def add_step(
        self,
        component: str,
        message: str,
        metadata: Optional[Dict[str, Any]] = None,
        status: str = "success",
        elapsed_time_ms: float = 0.0,
    ) -> TraceStep:
        step_obj = TraceStep(
            step=len(self.steps) + 1,
            component=component,
            status=status,
            message=message,
            metadata=metadata or {},
            elapsed_time_ms=round(elapsed_time_ms, 2),
        )
        self.steps.append(step_obj)
        return step_obj
