import time
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class TraceStep(BaseModel):
    step_number: int
    name: str
    status: str = "COMPLETED"
    details: Dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0
    timestamp: float = Field(default_factory=time.time)


class ExecutionTrace(BaseModel):
    session_id: str
    steps: List[TraceStep] = Field(default_factory=list)
    total_duration_ms: float = 0.0

    def add_step(self, name: str, details: Dict[str, Any], duration_ms: float = 0.0, status: str = "COMPLETED"):
        step = TraceStep(
            step_number=len(self.steps) + 1,
            name=name,
            status=status,
            details=details,
            duration_ms=round(duration_ms, 2),
            timestamp=time.time()
        )
        self.steps.append(step)
