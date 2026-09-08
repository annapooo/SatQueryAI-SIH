from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    app: str = "SatQuery AI"
    version: str = "0.1.0"
    timestamp: str
    environment: str


class ValidateResponse(BaseModel):
    valid: bool
    errors: List[str] = Field(default_factory=list)


class ModelInfoResponse(BaseModel):
    models: Dict[str, Any]
    tools: List[Dict[str, str]]


class AnalyzeResponse(BaseModel):
    session_id: str
    query: str
    routed_tool: Optional[str]
    answer: str
    confidence: float
    evidence: Dict[str, Any]
    execution_trace: Dict[str, Any]
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: str
    details: Optional[Dict[str, Any]] = None
