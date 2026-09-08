from typing import List, Optional
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    query: str = Field(..., description="Natural language prompt/question about the satellite image(s)")
    image_paths: List[str] = Field(default_factory=list, description="List of local or uploaded file paths to satellite images (1 or 2)")
    session_id: Optional[str] = Field(None, description="Optional client session identifier")


class ValidateRequest(BaseModel):
    query: str
    image_paths: List[str] = Field(default_factory=list)
