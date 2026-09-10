from fastapi import APIRouter, Depends
from app.api.dependencies import get_model_registry, get_tool_registry
from app.models.registry import ModelRegistry
from app.agent.registry import ToolRegistry
from app.api.schemas.responses import ModelInfoResponse

router = APIRouter()


@router.get("/models", response_model=ModelInfoResponse)
async def list_models(
    model_reg: ModelRegistry = Depends(get_model_registry),
    tool_reg: ToolRegistry = Depends(get_tool_registry),
):
    """List loaded remote-sensing models and registered agent specialist tools."""
    return ModelInfoResponse(
        models=model_reg.list_models(),
        tools=tool_reg.list_tools(),
    )


@router.get("/models/vqa/status")
async def get_vqa_runtime_status():
    """Get runtime status of the Remote-Sensing VQA engine (Real VLM vs Mock)."""
    from app.tools.vqa.factory import get_vqa_status
    return get_vqa_status()

