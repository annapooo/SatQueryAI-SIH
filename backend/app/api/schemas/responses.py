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
    tools: List[Dict[str, Any]]


class AnalyzeResponse(BaseModel):
    request_id: Optional[str] = None
    session_id: str
    query: str
    task: Optional[str] = None
    routed_tool: Optional[str] = None
    routing_decision: Optional[Dict[str, Any]] = None
    agent_decision: Optional[Dict[str, Any]] = None
    answer: str
    confidence: Optional[float] = None
    evidence: Dict[str, Any] = Field(default_factory=dict)
    structured_output: Dict[str, Any] = Field(default_factory=dict)
    execution_trace: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    boxes: Optional[List[Dict[str, Any]]] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: str
    details: Optional[Dict[str, Any]] = None
