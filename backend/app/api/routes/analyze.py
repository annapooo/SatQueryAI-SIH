from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from typing import List, Optional
from app.api.dependencies import get_orchestrator
from app.agent.controller import Orchestrator
from app.api.schemas.requests import AnalyzeRequest
from app.api.schemas.responses import AnalyzeResponse
from app.core.exceptions import ValidationError, ToolExecutionError
from app.core.storage import save_upload_file
from app.core.logging import logger

router = APIRouter()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_query(
    request: AnalyzeRequest,
    agent: Orchestrator = Depends(get_orchestrator)
):
    """Analyze query with local/specified image paths via Orchestrator agent."""
    try:
        result = await agent.run(
            query=request.query,
            image_paths=request.image_paths,
            session_id=request.session_id
        )
        return AnalyzeResponse(**result)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.message)
    except ToolExecutionError as e:
        raise HTTPException(status_code=500, detail=e.message)
    except Exception as e:
        logger.exception("Unexpected error during analysis")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze/upload", response_model=AnalyzeResponse)
async def analyze_with_upload(
    query: str = Form(...),
    files: List[UploadFile] = File(...),
    agent: Orchestrator = Depends(get_orchestrator)
):
    """Upload 1 or 2 satellite images and immediately trigger agent analysis."""
    saved_paths = []
    for file in files:
        contents = await file.read()
        saved_path = save_upload_file(contents, file.filename or "upload.png")
        saved_paths.append(str(saved_path))

    try:
        result = await agent.run(query=query, image_paths=saved_paths)
        return AnalyzeResponse(**result)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.message)
    except ToolExecutionError as e:
        raise HTTPException(status_code=500, detail=e.message)
    except Exception as e:
        logger.exception("Unexpected error during upload analysis")
        raise HTTPException(status_code=500, detail=str(e))
