from typing import Dict, Optional, List
from app.tools.base import BaseSpecialistTool
from app.tools.vqa.tool import VQATool
from app.tools.change_detection.tool import ChangeDetectionTool
from app.tools.optical_sar.tool import OpticalSARTool
from app.core.logging import logger


class ToolRegistry:
    """Registry maintaining available specialist tools."""

    def __init__(self):
        self._tools: Dict[str, BaseSpecialistTool] = {}
        self._register_default_tools()

    def _register_default_tools(self):
        self.register(VQATool())
        self.register(ChangeDetectionTool())
        self.register(OpticalSARTool())

    def register(self, tool: BaseSpecialistTool) -> None:
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name} (req_images: {tool.required_images})")

    def get(self, tool_name: str) -> Optional[BaseSpecialistTool]:
        return self._tools.get(tool_name)

    def list_tools(self) -> List[Dict[str, str]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "required_images": str(t.required_images)
            }
            for t in self._tools.values()
        ]


tool_registry = ToolRegistry()
