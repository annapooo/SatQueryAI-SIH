from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from pydantic import BaseModel


class ToolResult(BaseModel):
    tool_name: str
    status: str
    answer: str
    confidence: float
    evidence: Dict[str, Any] = {}
    metadata: Dict[str, Any] = {}
    execution_time_ms: float = 0.0


class BaseSpecialistTool(ABC):
    """Abstract base class for all specialist tools."""

    name: str = "base_tool"
    description: str = "Base remote-sensing tool"
    required_images: int = 1

    @abstractmethod
    async def execute(self, query: str, image_paths: List[str], **kwargs) -> ToolResult:
        """Execute tool analysis on the input images with the given natural language query."""
        pass
