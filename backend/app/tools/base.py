from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, TYPE_CHECKING
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from app.agent.context import AnalysisContext


class ToolResult(BaseModel):
    """Standardized result returned by all specialist tools."""
    tool: str
    status: str = "success"  # "success" | "error" | "partial"
    answer: str
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence: Dict[str, Any] = Field(default_factory=dict)
    structured_output: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    models: List[str] = Field(default_factory=list)


class BaseTool(ABC):
    """Abstract interface for all SatQuery AI specialist tools."""

    name: str = "base_tool"
    description: str = "Abstract base remote sensing tool"
    supported_tasks: List[str] = []

    def can_handle(self, context: AnalysisContext) -> bool:
        """Check whether this tool can handle the given analysis context."""
        return True

    @abstractmethod
    async def run(self, context: AnalysisContext) -> ToolResult:
        """Execute the tool analysis synchronously or asynchronously."""
        pass


# Backward compatibility alias
BaseSpecialistTool = BaseTool
