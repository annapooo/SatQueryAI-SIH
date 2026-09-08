from fastapi import APIRouter
from app.api.schemas.requests import ValidateRequest
from app.api.schemas.responses import ValidateResponse
from app.agent.validator import InputValidator

router = APIRouter()


@router.post("/validate", response_model=ValidateResponse)
async def validate_inputs(request: ValidateRequest):
    """Validate query string and satellite image paths before analysis."""
    valid, errors = InputValidator.validate(request.query, request.image_paths)
    return ValidateResponse(valid=valid, errors=errors)
