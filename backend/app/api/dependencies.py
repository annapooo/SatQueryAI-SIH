from app.agent.controller import orchestrator, Orchestrator
from app.agent.registry import tool_registry, ToolRegistry
from app.models.registry import model_registry, ModelRegistry


def get_orchestrator() -> Orchestrator:
    return orchestrator


def get_tool_registry() -> ToolRegistry:
    return tool_registry


def get_model_registry() -> ModelRegistry:
    return model_registry
