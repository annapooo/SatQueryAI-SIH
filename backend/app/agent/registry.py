from typing import Dict, Optional, List, Any
from app.tools.base import BaseTool
from app.core.logging import logger


class ToolRegistry:
    """
    Central registry mapping task names and tool identifiers to specialist BaseTool instances.
    """

    def __init__(self):
        self._task_map: Dict[str, BaseTool] = {}
        self._tools_by_name: Dict[str, BaseTool] = {}
        self._initialized = False

    def _ensure_default_tools(self) -> None:
        """Lazily register default remote-sensing specialist tools."""
        if not self._initialized:
            self._initialized = True
            from app.tools.vqa.tool import VQATool
            from app.tools.change_detection.tool import ChangeDetectionTool
            from app.tools.optical_sar.tool import OpticalSARTool

            self.register(VQATool())
            self.register(ChangeDetectionTool())
            self.register(OpticalSARTool())

    def register(self, tool: BaseTool) -> None:
        """Register a specialist tool and map its supported tasks."""
        self._tools_by_name[tool.name] = tool
        for task in tool.supported_tasks:
            self._task_map[task] = tool
            logger.info(f"ToolRegistry: Mapped task '{task}' -> Tool '{tool.name}'")
        logger.info(f"ToolRegistry: Registered tool '{tool.name}'")

    def get(self, task: str) -> Optional[BaseTool]:
        """Retrieve a tool by task name or tool name."""
        self._ensure_default_tools()
        if task in self._task_map:
            return self._task_map[task]
        if task in self._tools_by_name:
            return self._tools_by_name[task]
        return None

    def has(self, task: str) -> bool:
        """Check if a task or tool name is registered."""
        self._ensure_default_tools()
        return task in self._task_map or task in self._tools_by_name

    def list_tools(self) -> List[Dict[str, Any]]:
        """List all unique registered tools with their tasks and descriptions."""
        self._ensure_default_tools()
        unique_tools = list(self._tools_by_name.values())
        return [
            {
                "name": t.name,
                "description": t.description,
                "supported_tasks": t.supported_tasks,
            }
            for t in unique_tools
        ]


tool_registry = ToolRegistry()
